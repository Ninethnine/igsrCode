import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

from math import ceil
import os
import logging
from pathlib import Path
import json
import time
from time import gmtime, strftime
import importlib.util
import sys
import torch
from torch import optim
import torch.backends.cudnn as cudnn
from torch.cuda.amp import GradScaler

from cn_clip.clip import load
from cn_clip.clip.new_model import convert_weights, convert_state_dict, resize_pos_embed, CLIP
from cn_clip.clip.new_model import Classifier, SemanticAttn
from new_train import train, evaluate
from new_data import get_data
from params import parse_args
from logger import setup_primary_logging, setup_worker_logging
from scheduler import cosine_lr

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        if p.grad is not None:
            p.grad.data = p.grad.data.float()

def is_master(args):
    return True #单卡保持主进程

def torch_version_str_compare_lessequal(version1, version2):
    v1 = [int(entry) for entry in version1.split("+")[0].split(".")]
    v2 = [int(entry) for entry in version2.split("+")[0].split(".")]
    assert len(v1) == 3
    assert len(v2) == 3
    return sorted([v1, v2])[0] == v1

def main():
    args = parse_args()

    args.local_device_rank = 0
    cuda_available = torch.cuda.is_available()
    args.device = torch.device("cuda:0" if cuda_available else "cpu")
    args.rank = 0
    args.world_size = 1
    args.aggregate = False
    if hasattr(args, "gather_with_grad"):
        args.gather_with_grad = False
    args.use_bn_sync = False 

    time_suffix = strftime("%Y-%m-%d-%H-%M-%S", gmtime())
    args.log_path = os.path.join(args.logs, args.name, f"out_{time_suffix}.log")
    args.checkpoint_path = os.path.join(args.logs, args.name, "checkpoints")
    os.makedirs(args.checkpoint_path, exist_ok=True)

    assert args.precision in ['amp', 'fp16', 'fp32']

    args.log_level = logging.DEBUG if args.debug else logging.INFO
    log_queue = setup_primary_logging(args.log_path, args.log_level, args.rank)
    setup_worker_logging(args.rank, log_queue, args.log_level)

    vision_model_config_file = f"./model_configs/{args.vision_model.replace('/', '-')}.json"
    text_model_config_file = f"./model_configs/{args.text_model.replace('/', '-')}.json"
    print('Loading vision model config from', vision_model_config_file)
    print('Loading text model config from', text_model_config_file)
    assert os.path.exists(vision_model_config_file)
    assert os.path.exists(text_model_config_file)

    with open(vision_model_config_file, 'r') as fv, open(text_model_config_file, 'r') as ft:
        model_info = json.load(fv)
        if isinstance(model_info.get('vision_layers'), str):
            model_info['vision_layers'] = eval(model_info['vision_layers'])
        for k, v in json.load(ft).items():
            model_info[k] = v
    model_info['use_flash_attention'] = args.use_flash_attention

    model = CLIP(**model_info)
    classifier_model = Classifier(512, args.num_class)
    attn_model = SemanticAttn()

    if args.clip_weight_path is not None:
        assert os.path.exists(args.clip_weight_path), "Pretrained CLIP weight not exists!"
    if args.bert_weight_path is not None:
        assert os.path.exists(args.bert_weight_path), "Pretrained BERT weight not exists!"
    load(model, clip_path=args.clip_weight_path, bert_path=args.bert_weight_path,
         use_flash_attention=args.use_flash_attention)

    if args.precision in ("amp", "fp32"):
        convert_models_to_fp32(model)
    if cuda_available:
        model = model.to(args.device)
        classifier_model = classifier_model.to(args.device)
    if args.precision == "fp16":
        convert_weights(model)

    if args.grad_checkpointing:
        assert not torch_version_str_compare_lessequal(torch.__version__, "1.8.0"), \
            "grad_checkpointing 不支持 torch<=1.8.0"
        model.set_grad_checkpointing()
        logging.info("Grad-checkpointing activated.")

    if args.use_flash_attention:
        assert importlib.util.find_spec("flash_attn"), "flash_attn is not installed."
        logging.info("Using FlashAttention.")

    data = get_data(args, epoch_id=0, max_txt_length=args.context_length) #加载数据集
    exclude = lambda n: "bn" in n or "ln" in n or "bias" in n or 'logit_scale' in n
    include = lambda n: not exclude(n)

    named_parameters = list(model.named_parameters())
    gain_or_bias_params = [p for n, p in named_parameters if exclude(n) and p.requires_grad]
    rest_params = [p for n, p in named_parameters if include(n) and p.requires_grad]

    if args.train_data is None:
        optimizer = None
        scheduler = None
    else:
        optimizer = optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.},
                {"params": rest_params, "weight_decay": args.wd},
            ],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
        num_batches = data["train"].dataloader.num_batches
        if args.max_steps is not None:
            args.max_epochs = ceil(args.max_steps * args.accum_freq / num_batches)
        else:
            assert args.max_epochs is not None and args.max_epochs > 0
            args.max_steps = (num_batches // args.accum_freq) * args.max_epochs
        total_steps = args.max_steps
        scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps)

    scaler = GradScaler(enabled=(args.precision == "amp"))

    if is_master(args):
        logging.info("Params:")
        params_file = os.path.join(args.logs, args.name, f"params_{time_suffix}.txt")
        with open(params_file, "w", encoding="utf-8") as f:
            for name in sorted(vars(args)):
                val = getattr(args, name)
                f.write(f"{name}: {val}\n")

    logging.info(f"Use device: {args.device} for training") #记录参数

    if is_master(args) and args.mask_ratio > 0 and args.vision_model in ['RN50']:
        logging.info("Note: mask_ratio>0 (FLIP) 只对 ViT 生效，ResNet 无效。")

    start_epoch = 0
    steps = 0

    if args.resume is not None and os.path.isfile(args.resume):
        logging.info(f"=> begin to load checkpoint '{args.resume}'") #加载断点
        checkpoint = torch.load(args.resume, map_location="cpu") #加载断点
        sd = {k: v for k, v in checkpoint["state_dict"].items() if "bert.pooler" not in k} #去掉bert.pooler部分
        resize_pos_embed(sd, model, prefix="")
        if args.use_flash_attention:
            sd = convert_state_dict(sd) #转换state_dict以适应FlashAttention
        model.load_state_dict(sd, strict=False)

        if not args.reset_data_offset:
            start_epoch = checkpoint.get("epoch", 0)
            steps = checkpoint.get("step", 0)
            data = get_data(args, epoch_id=start_epoch, max_txt_length=args.context_length)

        if not args.reset_optimizer and optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
            logging.info("=> optimizer state restored")
        logging.info(f"=> loaded checkpoint '{args.resume}' (epoch {start_epoch} @ {steps} steps)")
    else:
        if args.resume:
            logging.info(f"=> no checkpoint found at '{args.resume}'")

    cudnn.benchmark = True
    cudnn.deterministic = False
    args.should_save = (args.logs and args.logs.lower() != 'none')

    teacher_model = None
    memory_dict = {}
    speaker_list = []

    for epoch in range(start_epoch, args.max_epochs):
        logging.info(f'Start epoch {epoch + 1}')
        num_steps_this_epoch = train(
            model, classifier_model, attn_model, data, memory_dict, speaker_list,
            epoch, optimizer, scaler, scheduler, args, steps
        )
        steps += num_steps_this_epoch

        if epoch + 1 < args.max_epochs:
            data = get_data(args, epoch_id=epoch + 1, max_txt_length=args.context_length)

        if args.should_save and num_steps_this_epoch > 0:
            t1 = time.time()
            save_path = os.path.join(args.checkpoint_path, f"epoch{epoch + 1}_{args.type}.pt")
            save_path_classifier = os.path.join(args.checkpoint_path, f"epoch{epoch + 1}_{args.type}_classifier.pt")

            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": steps,
                    "name": args.name,
                    "state_dict": model.state_dict() if not args.use_flash_attention else convert_state_dict(
                        model.state_dict()),
                    "optimizer": optimizer.state_dict(),
                },
                save_path,
            )
            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": steps,
                    "name": args.name,
                    "state_dict": classifier_model.state_dict() if not args.use_flash_attention else convert_state_dict(
                        classifier_model.state_dict()),
                    "optimizer": optimizer.state_dict(),
                },
                save_path_classifier,
            )
            logging.info(f"Saved checkpoints (writing took {time.time() - t1:.2f}s)")

            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": steps,
                    "name": args.name,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                os.path.join(args.checkpoint_path, f"epoch_latest_{args.type}.pt"),
            )
            torch.save(
                {
                    "epoch": epoch + 1,
                    "step": steps,
                    "name": args.name,
                    "state_dict": classifier_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                },
                os.path.join(args.checkpoint_path, f"epoch_latest_classifier.pt"),
            )

        evaluate(model, data, 1, args, classifier_model, is_test=1)

if __name__ == "__main__":
    main()
