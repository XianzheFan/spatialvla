import os
import torch
import itertools
from pathlib import Path
from PIL import Image, ImageFile
from torch.utils.data import IterableDataset

IGNORE_INDEX = -100
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

from .oxe import OXE_NAMED_MIXTURES, get_oxe_dataset_kwargs_and_weights
from .utils.data_utils import NormalizationType, save_dataset_statistics
from .rlds import dataset_statistics, build_interleaved_dataset

class OpenXIterableDataset(IterableDataset):
    """Dataset for supervised fine-tuning."""

    def __init__(
        self,
        data_root_dir,
        output_dir,
        data_mix,
        image_size=224,
        max_length=1024,
        is_train=True,
        shuffle_buffer_size=1000_000,
        tsfm_thread_muti=1,
        read_thread_muti=1,
        obs_backward_steps=0,
        obs_backward_delta=1,
        action_forward_steps=0,
        use_raw_dataloader=False,
        fix_raw_length=None,
        vla_processor=None,
    ):
        super(OpenXIterableDataset, self).__init__()
        self.data_root_dir = data_root_dir
        self.data_mix = data_mix
        self.use_raw_dataloader = use_raw_dataloader
        self.vla_processor = vla_processor
        self.image_size = image_size
        self.max_length = max_length
        self.is_train = is_train

        self.total_ranks = torch.distributed.get_world_size()
        self.current_rank = torch.distributed.get_rank()

        if self.data_mix in OXE_NAMED_MIXTURES:
            mixture_spec = OXE_NAMED_MIXTURES[self.data_mix]
        else:
            mixture_spec = [(os.path.join(self.data_mix, "1.0.0"), 1.0)]
        per_dataset_kwargs, weights = get_oxe_dataset_kwargs_and_weights(
            self.data_root_dir,
            mixture_spec,
            load_camera_views=("primary",),
            load_depth=False,
            load_proprio=False,
            load_language=True,
            action_proprio_normalization_type=NormalizationType.BOUNDS_Q99,
        )
        self.dataset_num = len(weights)
        self.rlds_config = dict(
            traj_transform_kwargs=dict(
                backward_windows_size=obs_backward_steps,  # If we wanted to feed / predict more than one step
                backward_delta=obs_backward_delta,
                forward_window_size=action_forward_steps,  # For action chunking
                skip_unlabeled=True,  # Skip trajectories without language labels
                goal_relabeling_strategy="uniform",  # Goals are currently unused
            ),
            frame_transform_kwargs=dict(
                resize_size=(self.image_size, self.image_size),
                num_parallel_calls=16,  # For CPU-intensive ops (decoding, resizing, etc.)
            ),
            dataset_kwargs_list=per_dataset_kwargs,
            shuffle_buffer_size=shuffle_buffer_size,
            sample_weights=weights,
            balance_weights=True,
            traj_transform_threads=len(mixture_spec) * tsfm_thread_muti,
            traj_read_threads=len(mixture_spec) * read_thread_muti,
            train=self.is_train,
            shuffle_seed=3407 * self.current_rank,
        )        
        self.rlds_config["frame_transform_kwargs"].update(
            {
                "image_augment_kwargs": dict(
                    random_resized_crop=dict(scale=[0.9, 0.9], ratio=[1.0, 1.0]),
                    random_brightness=[0.2],
                    random_contrast=[0.8, 1.2],
                    random_saturation=[0.8, 1.2],
                    random_hue=[0.05],
                    augment_order=[
                        "random_resized_crop",
                        "random_brightness",
                        "random_contrast",
                        "random_saturation",
                        "random_hue",
                    ],
                )
            }
        )
        self.rlds_dataset = None
        expected_length, self.ds_stats, self.sample_weights = dataset_statistics(**self.rlds_config)
        self.raw_length = expected_length * self.dataset_num

        # NOTE: in staget 2 ptraining, we use much less data, thus the resume'll stop immediately
        # set a fixed dataset length avoids the unexceptable traing interrupt
        if fix_raw_length:
            self.raw_length = fix_raw_length
            print(f"[Dataset] set a fixed dataset length {fix_raw_length} avoids the unexceptable traing interrupt!")

        
        self.ds_stats_pc = save_dataset_statistics(self.ds_stats, Path(output_dir) / "ds_stats.json")

    def __len__(self):
        if self.use_raw_dataloader:
            return self.raw_length // self.total_ranks
        else:
            return self.raw_length

    def multi_modal_get_item(self, data_item):
        pixel_values_seq = []
        
        # TODO: add mutiple image inputs support (processor, model)
        for image_primary in data_item["observation"]["image_primary"]:  # (t h w c)
            image = Image.fromarray(image_primary)
            pixel_values_seq += [image] # [c h w]

        actions = torch.from_numpy(data_item["action"])  # (t e)
        lang = data_item["task"]["language_instruction"].lower()
        if isinstance(lang, bytes): lang = lang.decode()
        
        # TODO: move to processor
        ret = self.vla_processor(
            text=lang, 
            images=pixel_values_seq,
            suffix_actions=actions,
            return_tensors="pt",
            padding=False,
            max_length=self.max_length,
            truncation=True,
            do_normalize=False, # do not normalize the image for zoe
        )

        model_inputs = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            token_type_ids=ret["token_type_ids"][0],
            attention_mask=ret["attention_mask"][0],
            pixel_values=ret["pixel_values"],
            intrinsic=ret["intrinsic"],
            actions=actions,
        )
        return model_inputs

    def __iter__(self):
        if self.rlds_dataset is None:
            self.rlds_dataset = build_interleaved_dataset(weights=self.sample_weights, dataset_statistics=self.ds_stats, **self.rlds_config).as_numpy_iterator()
            if torch.utils.data.get_worker_info() is not None:
                worker_total_num = torch.utils.data.get_worker_info().num_workers
                worker_id = torch.utils.data.get_worker_info().id
            else:
                worker_id = 0
                worker_total_num = 1
            self.rlds_dataset = itertools.islice(iter(self.rlds_dataset), worker_id, None, worker_total_num)

        for i, data_item in enumerate(self.rlds_dataset):
            ret = self.multi_modal_get_item(data_item)
            if i < len(self):
                yield ret
            else:
                break


from vla_network.dataset.dataset import MixDataset
from vla_network.config.define import AugImgConfig
from vla_network.dataset.dataset import VLADataConfig, MixDatasetConfig, DataPreprocessor

import numpy as np


def normalize(
    data, stats, normalization_type: NormalizationType
):
    if normalization_type == NormalizationType.NORMAL:
        mask = stats.get(
            "mask", np.ones_like(stats["mean"], dtype=bool)
        )
        ret = np.where(mask, (data - stats["mean"]) / (stats["std"] + 1e-8), data)
        return ret

    elif normalization_type in [NormalizationType.BOUNDS, NormalizationType.BOUNDS_Q99]:
        if normalization_type == NormalizationType.BOUNDS:
            low = stats["min"]
            high = stats["max"]
        elif normalization_type == NormalizationType.BOUNDS_Q99:
            low = stats["q01"]
            high = stats["q99"]
        mask = stats.get(
            "mask", np.ones_like(stats["min"], dtype=bool)
        )
        ret = np.where(
            mask,
            np.clip(2 * (data - low) / (high - low + 1e-8) - 1, -1, 1),
            data
        )

        # Note (Moo Jin): Map unused action dimensions (i.e., dimensions where min == max) to all 0s.
        zeros_mask = stats["min"] == stats["max"]
        ret = np.where(zeros_mask, 0., ret)
        return ret

    raise ValueError(f"Unknown Normalization Type {normalization_type}")


class RLDSIterableDataset(IterableDataset):
    def __init__(self, vla_processor, tokenizer, training_args, use_raw_dataloader):
        self.use_raw_dataloader = use_raw_dataloader
        self.vla_processor = vla_processor
        vla_data_config = VLADataConfig(
            exp_name="spatialvla_"+training_args.run_name.split("/")[-1],
            train_datasets=MixDatasetConfig(
                datasets=["/mnt/project/depthvla/condiment_cup_rlds"], datasets_type=["franka"], datasets_weight=["1"]
                # datasets=["/mnt/project/depthvla/post-training"], datasets_type=["franka"], datasets_weight=["1"]
                # datasets=["/mnt/project/simvla/data/vla_franka_front_side"], datasets_type=["rlds"], datasets_weight=["1"]
                # datasets=["/mnt/project/simvla/data/deploy-data/front-depth-side-290cat-200w/graspsim_train"], datasets_type=["rlds"], datasets_weight=["1"]
            ),
            tokenizer=tokenizer,
            robot='epiclab_franka',
            action_token_num=256,
            img_steps=1,
            img_key=["side", "front"],
            image_size=None,
            anything_prob=0.2,
            proprio_len=2,
            action_len=4,
            action_rel_len=0,
            dt_steps=3,
            # robot_rep="xyz_rpy",  # pretrain
            # goal_rep="xyz_rpy",
            robot_rep="identity",  # real-world finetune
            goal_rep="identity",
            tokenizer_type="ratio_min_max_uniform",
            tokenizer_ratio_limit=0.01,
            count_num=10000 if "DEBUG_PORT" not in os.environ else 100,
            trans_noise=0.01,
            rot_noise=0.05,
            aug_img_config=AugImgConfig(
                brightness=0.2,  # pretrain
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            brightness_img="front",
            brightness_threshold=50,
            crop_mode=dict(),
            use_bbox=0,
            use_depth=1,
        )
        self.mix_dataset = MixDataset.init_mix(vla_data_config, vla_data_config.train_datasets, train=True, inference=False, setup=True)
        self.ds_stats_pc = {
            "stereo_vla": {
                "proprio": {
                    "mean": [0.],
                    "std": [0.],
                    "q01": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.min_proprio.tolist(),
                    "q99": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.max_proprio.tolist(),
                    "min": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.min_proprio.tolist(),
                    "max": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.max_proprio.tolist(),
                },
                "action": {
                    "mean": [0.],
                    "std": [0.],
                    "q01": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.min_action.tolist(),
                    "q99": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.max_action.tolist(),
                    "min": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.min_action.tolist(),
                    "max": self.mix_dataset.datasets[0].preprocessor.robot_tokenizer.max_action.tolist(),
                },
            }
        }
        def dict_to_numpy(d):
            if isinstance(d, dict):
                return {k: dict_to_numpy(v) for k, v in d.items()}
            elif isinstance(d, list):
                return np.array(d)
            else:
                return d
        self.ds_stats_pc_np = dict_to_numpy(self.ds_stats_pc)

    def __len__(self):
        return int(1e7)

    def __iter__(self):
        preprocessor: DataPreprocessor = self.mix_dataset.datasets[0].preprocessor
        while True:
            sample = self.mix_dataset.load_raw()
            trans_dic = preprocessor.transform_input(sample, aug=True)
            ret = self.vla_processor(
                text=sample.instruction,
                images=sample.images["front"][-1],
                suffix_actions=normalize(trans_dic["action"], self.ds_stats_pc_np["stereo_vla"]["action"], NormalizationType.BOUNDS_Q99),
                return_tensors="pt",
                padding=False,
                max_length=1000,
                truncation=True,
                do_normalize=False,
            )
            yield dict(
                input_ids=ret["input_ids"][0],
                labels=ret["labels"][0],
                token_type_ids=ret["token_type_ids"][0],
                attention_mask=ret["attention_mask"][0],
                pixel_values=ret["pixel_values"],
                intrinsic = torch.tensor([
                    [322.6666666666667, 0.0,               128.0],
                    [0.0,               322.6666666666667, 128.0],
                    [0.0,               0.0,               1.0  ]
                ], dtype=torch.float32),
                actions=normalize(trans_dic["action"], self.ds_stats_pc_np["stereo_vla"]["action"], NormalizationType.BOUNDS_Q99),
                depths=sample.depths["front"][-1],
            )


def build_datasets(
    training_args,
    data_args,
    output_dir,  # NOTE: from training_args.output_dir
    vla_processor=None,
    tokenizer=None,
) -> IterableDataset:
    if False:
        train_dataset = OpenXIterableDataset(
            data_args.data_root_dir,
            output_dir,
            data_args.data_mix,
            is_train=True,
            max_length=data_args.max_seq_length,
            shuffle_buffer_size=data_args.shuffle_buffer_size,
            tsfm_thread_muti=data_args.tsfm_thread_muti,
            read_thread_muti=data_args.read_thread_muti,
            obs_backward_steps=data_args.obs_backward_steps,
            obs_backward_delta=data_args.obs_backward_delta,
            action_forward_steps=data_args.action_forward_steps,
            use_raw_dataloader=data_args.use_raw_dataloader,
            fix_raw_length=data_args.fix_raw_length,
            vla_processor=vla_processor,
        )
    else:
        train_dataset = RLDSIterableDataset(
            vla_processor, tokenizer, training_args,
            use_raw_dataloader=data_args.use_raw_dataloader,
        )
    eval_dataset = None
    return train_dataset, eval_dataset
