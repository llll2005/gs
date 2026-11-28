import concurrent.futures
import json
import math
import os.path
import threading
import queue
import shutil
from concurrent.futures import ThreadPoolExecutor
from rich.progress import track
import random
from typing import Literal, Tuple, Optional, Any
from PIL import Image
import numpy as np
import cv2
import torch.utils.data
from lightning import LightningDataModule
from lightning.pytorch.utilities.types import EVAL_DATALOADERS, TRAIN_DATALOADERS

from internal.cameras.cameras import CameraType, Camera
from internal.dataparsers import DataParserConfig, ImageSet
from internal.utils.graphics_utils import store_ply, BasicPointCloud
from internal.utils.view_balance import coverage_view_weights, epoch_order

from tqdm import tqdm


class Dataset(torch.utils.data.Dataset):
    def __init__(
            self,
            image_set: ImageSet,
            undistort_image: bool = True,
            camera_device: torch.device = None,
            image_device: torch.device = None,
            image_uint8: bool = False,
    ) -> None:
        super().__init__()
        self.image_set = image_set
        self.undistort_image = undistort_image

        if camera_device is None:
            camera_device = torch.device("cpu")
        if image_device is None:
            image_device = torch.device("cpu")
        self.camera_device = camera_device
        self.image_device = image_device
        self.image_uint8 = image_uint8

        self.image_cameras: list[Camera] = [i.to_device(camera_device) for i in image_set.cameras]  # store undistorted camera

    def __len__(self):
        return len(self.image_set)

    def get_image(self, index) -> Tuple[str, torch.Tensor, Optional[torch.Tensor]]:
        if self.image_set.image_paths[index] is None:
            return self.image_set.image_names[index], None, None

        pil_image = Image.open(self.image_set.image_paths[index])
        cam_w, cam_h = int(self.image_cameras[index].width), int(self.image_cameras[index].height)
        if pil_image.size != (cam_w, cam_h):
            pil_image = pil_image.resize((cam_w, cam_h), Image.LANCZOS)
        numpy_image = np.array(pil_image, dtype=np.uint8)

        # undistort image
        if self.undistort_image is True:
            assert self.image_uint8 == False
            # TODO: validate this undistortion implementation
            camera = self.image_set.cameras[index]  # get original camera
            distortion = camera.distortion_params
            if distortion is not None and torch.any(distortion != 0.):
                # TODO: support fisheye camera model
                assert camera.camera_type == CameraType.PERSPECTIVE
                # build intrinsics matrix
                intrinsics_matrix = np.eye(3)
                intrinsics_matrix[0, 0] = float(camera.fx)  # fx
                intrinsics_matrix[1, 1] = float(camera.fy)  # fy
                intrinsics_matrix[0, 2] = float(camera.cx)  # cx
                intrinsics_matrix[1, 2] = float(camera.cy)  # cy
                # calculate new intrinsics matrix, without black border
                image_shape = (int(camera.width), int(camera.height))
                distortion = distortion.numpy()
                new_intrinsics_matrix, _ = cv2.getOptimalNewCameraMatrix(
                    intrinsics_matrix,
                    distortion,
                    image_shape,
                    0,
                    image_shape,
                )
                # undistort image
                undistorted_image = cv2.undistort(numpy_image, intrinsics_matrix, distortion, None, new_intrinsics_matrix)
                # update variables
                numpy_image = undistorted_image
                # update image camera
                self.image_cameras[index].camera_type = torch.tensor(CameraType.PERSPECTIVE)
                self.image_cameras[index].fx = torch.tensor(new_intrinsics_matrix[0, 0], dtype=torch.float)
                self.image_cameras[index].fy = torch.tensor(new_intrinsics_matrix[1, 1], dtype=torch.float)
                self.image_cameras[index].cx = torch.tensor(new_intrinsics_matrix[0, 2], dtype=torch.float)
                self.image_cameras[index].cy = torch.tensor(new_intrinsics_matrix[1, 2], dtype=torch.float)
                self.image_cameras[index].distortion_params = torch.zeros((4,), dtype=torch.float)

                if "PREVIEW_UNDISTORTED_IMAGE" in os.environ:
                    undistorted_pil_image = Image.fromarray(undistorted_image)
                    image_save_path = os.path.join(os.environ["PREVIEW_UNDISTORTED_IMAGE"], self.image_set.image_names[index])
                    os.makedirs(os.path.dirname(image_save_path), exist_ok=True)
                    undistorted_pil_image.save(image_save_path, quality=100)

        # ★ 2026-09-17：uint8 快取（RAM 省 4 倍）。本資料集是 RGBA 而 alpha 全為 255 => 合成結果就是 RGB，
        #   丟掉 alpha 逐位元不變；只要有一個非不透明像素，這一張就退回原本的 float 路徑（同樣逐位元不變）。
        _uint8_this = self.image_uint8
        if _uint8_this and numpy_image.ndim == 3 and numpy_image.shape[2] == 4:
            if bool((numpy_image[:, :, 3] == 255).all()):
                numpy_image = np.ascontiguousarray(numpy_image[:, :, :3])
            else:
                _uint8_this = False
        if _uint8_this:
            image = torch.from_numpy(numpy_image)
            assert image.dtype == torch.uint8
            assert image.shape[2] == 3
        else:
            image = torch.from_numpy(numpy_image.astype(np.float64) / 255.0)
            # remove alpha channel
            if image.shape[2] == 4:
                # TODO: sync background color with model.background_color
                background_color = torch.tensor([0., 0., 0.])
                image = image[:, :, :3] * image[:, :, 3:4] + background_color * (1 - image[:, :, 3:4])
            image = image.to(torch.float)

        mask = None
        if self.image_set.mask_paths[index] is not None:
            pil_image = Image.open(self.image_set.mask_paths[index])
            mask = torch.from_numpy(np.array(pil_image))
            # mask must be single channel
            assert len(mask.shape) == 2, "the mask image must be single channel"
            # the shape of the mask must match to the image
            assert mask.shape[:2] == image.shape[:2], \
                "the shape of mask {} doesn't match to the image {}".format(mask.shape[:2], image.shape[:2])
            mask = (mask == 0).unsqueeze(-1).expand(*image.shape)  # True is the masked pixels
            mask = mask.permute(2, 0, 1).to(self.image_device)  # [channel, height, width]

        image = image.permute(2, 0, 1).to(self.image_device)  # [channel, height, width]

        return self.image_set.image_names[index], image, mask

    def get_extra_data(self, index):
        return self.image_set.extra_data_processor(self.image_set.extra_data[index])

    def __getitem__(self, index) -> Tuple[Camera, Tuple, Any]:
        return self.image_cameras[index], self.get_image(index), self.get_extra_data(index)


class CacheDataLoader(torch.utils.data.DataLoader):
    def __init__(
            self,
            dataset: torch.utils.data.Dataset,
            max_cache_num: int,
            shuffle: bool,
            seed: int = -1,
            distributed: bool = False,
            world_size: int = -1,
            global_rank: int = -1,
            async_caching: bool = False,
            view_weights=None,
            **kwargs,
    ):
        assert kwargs.get("batch_size", 1) == 1, "only batch_size=1 is supported"
        # ★ 2026-11-08 view_balance：每個 epoch 依權重有放回抽（None＝原本的 randperm）；權重對應 self.indices 的位置
        self.view_weights = view_weights

        self.dataset = dataset

        super().__init__(dataset=dataset, **kwargs)

        self.shuffle = shuffle
        self.max_cache_num = max_cache_num

        # image indices to use
        self.indices = list(range(len(self.dataset)))
        if distributed is True and self.max_cache_num != 0:
            assert world_size > 0
            assert global_rank >= 0
            image_num_to_use = math.ceil(len(self.indices) / world_size)
            start = global_rank * image_num_to_use
            end = start + image_num_to_use
            indices = self.indices[start:end]
            indices += self.indices[:image_num_to_use - len(indices)]
            self.indices = indices

            print("#{} distributed indices (total: {}): {}".format(os.getpid(), len(self.indices), self.indices))

        # cache all images if max_cache_num > len(dataset)
        if self.max_cache_num >= len(self.indices):
            self.max_cache_num = -1

        self.num_workers = kwargs.get("num_workers", 0)

        if self.max_cache_num < 0:
            # cache all data
            print("cache all images")
            from internal.utils.stage_timer import mark
            mark("快取全部影像 開始（{} 張）".format(len(self.indices)))
            self._write_cache_list()
            self.cached = self._cache_data(self.indices)
            mark("快取全部影像 完成")

        # use dedicated random number generator foreach dataloader
        if self.shuffle is True:
            assert seed >= 0, "seed must be provided when shuffle=True"
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)
            print("#{} dataloader seed to {}".format(os.getpid(), seed))

        self.async_caching = async_caching and self.max_cache_num > 0
        self.cache_output_queue = None
        self.cache_thread = None
        self.stop_caching = False
        if self.async_caching:
            self.cache_output_queue = queue.Queue(maxsize=1)
            self.cache_thread = threading.Thread(target=self._async_cache)
            self.cache_thread.start()

    def _epoch_weights(self):
        """★ 2026-11-29 view_importance：權重物件有 epoch_weights() 就每個 epoch 重算（動態）；否則照舊（靜態張量或 None）。"""
        w = self.view_weights
        return w.epoch_weights() if hasattr(w, "epoch_weights") else w

    def _async_cache(self):
        # TODO: GC will freeze program a while
        while not self.stop_caching:
            if self.shuffle is True:
                indices = epoch_order(len(self.indices), self.generator, self._epoch_weights())  # shuffle for each epoch
                # print("#{} 1st index: {}".format(os.getpid(), indices[0]))
            else:
                indices = self.indices.copy()

            not_cached = indices.copy()

            while not_cached and not self.stop_caching:
                # select self.max_cache_num images
                to_cache = not_cached[:self.max_cache_num]
                del not_cached[:self.max_cache_num]

                self.cache_output_queue.put(None)  # simulate a queue with zero size
                self.cache_output_queue.put(self._cache_data(to_cache, pbar_leave=False))

    def _write_cache_list(self):
        """★ 11-19 預讀下一塊（CITYGS_CACHE_LIST=<檔>）：把這次快取會讀的檔案（影像、遮罩、深度與可靠度 npy）依序寫成清單，
        給 scripts/lab/_common.sh 的 CITYGS_PREFETCH_NEXT 在上一塊訓練時（硬碟閒著）先讀進 page cache。只寫清單，不影響訓練。"""
        out = os.environ.get("CITYGS_CACHE_LIST", "")
        if not out:
            return
        try:
            ims = getattr(self.dataset, "image_set", None)
            if ims is None:
                return
            paths = []
            for i in self.indices:
                for x in (ims.image_paths[i], ims.mask_paths[i] if getattr(ims, "mask_paths", None) else None):
                    if isinstance(x, str):
                        paths.append(x)
                ex = ims.extra_data[i] if getattr(ims, "extra_data", None) else None
                for x in (ex if isinstance(ex, (tuple, list)) else (ex,)):
                    if isinstance(x, str) and os.path.isfile(x):
                        paths.append(x)
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out + ".tmp", "w") as fh:
                fh.write("\n".join(os.path.abspath(x) for x in paths) + "\n")
            os.replace(out + ".tmp", out)
            print(f"[prefetch] 快取清單 {len(paths):,} 個檔 => {out}", flush=True)
            if os.environ.get("CITYGS_CACHE_LIST_ONLY", "0") == "1":   # 只產清單（全場景前先把 16 塊的清單備好），不訓練
                print("[prefetch] CITYGS_CACHE_LIST_ONLY=1 => 只寫清單、結束行程", flush=True)
                os._exit(0)
        except Exception as e:                                   # 清單只是加速用，失敗不影響訓練
            print(f"⚠ [prefetch] 寫快取清單失敗：{e}", flush=True)

    def _cache_data(self, indices: list, pbar_leave: bool = True):
        cached = []
        # 把快取進度推到 train_status.txt。這一步在 284 張全解析度時約 90 秒，
        # 而 `block_id` 失效載入 5,621 張時它會吃掉約 35 GB RAM 後被 OOM killer 殺掉
        # —— 沒有這個進度，那種情況從外面看起來和「正常但慢」完全一樣。
        def _phase(k, n):
            try:
                from internal.utils.train_console import get_state
                st = get_state()
                st.set_footer(phase=f"快取影像 {k:,}/{n:,}（尚未開始訓練）")
                st.write_status_file()
            except Exception:
                pass

        _n = len(indices)
        _phase(0, _n)
        if self.num_workers > 0:
            with ThreadPoolExecutor(max_workers=self.num_workers) as e:
                for i in tqdm(
                        e.map(self.dataset.__getitem__, indices),
                        total=len(indices),
                        desc="#{} caching images (1st: {})".format(os.getpid(), indices[0]),
                        leave=pbar_leave,
                ):
                    cached.append(i)
                    if len(cached) % 16 == 0:
                        _phase(len(cached), _n)
        else:
            for i in tqdm(indices, desc="#{} loading images (1st: {})".format(os.getpid(), indices[0]), leave=pbar_leave):
                cached.append(self.dataset.__getitem__(i))
                if len(cached) % 16 == 0:
                    _phase(len(cached), _n)

        _phase(_n, _n)
        return cached

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset.__getitem__(idx)

    def __iter__(self):
        # TODO: support batching
        if self.max_cache_num < 0:
            if self.shuffle is True:
                indices = epoch_order(len(self.cached), self.generator, self._epoch_weights())  # shuffle for each epoch
                # print("#{} 1st index: {}".format(os.getpid(), indices[0]))
            else:
                indices = list(range(len(self.cached)))

            for i in indices:
                yield self.cached[i]
        else:
            if self.shuffle is True:
                indices = epoch_order(len(self.indices), self.generator, self._epoch_weights())  # shuffle for each epoch
                # print("#{} 1st index: {}".format(os.getpid(), indices[0]))
            else:
                indices = self.indices.copy()

            # print("#{} self.max_cache_num={}, indices: {}".format(os.getpid(), self.max_cache_num, indices))

            if self.max_cache_num == 0:
                # no cache
                for i in indices:
                    yield self.__getitem__(i)
            else:
                # cache
                # the list contains the data have not been cached
                not_cached = indices.copy()

                if self.async_caching:
                    while True:
                        cached = self.cache_output_queue.get()  # setting to None allows GC
                        assert cached is None
                        cached = self.cache_output_queue.get()
                        for i in cached:
                            yield i
                else:
                    while not_cached:
                        # select self.max_cache_num images
                        to_cache = not_cached[:self.max_cache_num]
                        del not_cached[:self.max_cache_num]

                        # cache
                        try:
                            del cached
                        except:
                            pass
                        cached = self._cache_data(to_cache, pbar_leave=False)

                        for i in cached:
                            yield i


class DataModule(LightningDataModule):
    def __init__(
            self,
            path: str,
            parser: DataParserConfig = None,
            distributed: bool = False,
            undistort_image: bool = False,
            val_on_train: bool = False,
            image_scale_factor: float = 1.,  # TODO
            train_max_num_images_to_cache: int = -1,
            val_max_num_images_to_cache: int = -1,
            test_max_num_images_to_cache: int = -1,
            num_workers: int = 2,
            add_background_sphere: bool = False,
            background_sphere_center: Literal["points", "cameras"] = "points",
            background_sphere_distance: float = 2.2,
            background_sphere_points: int = 204_800,
            background_sphere_color: Literal["random", "white"] = "random",
            background_sphere_min_altitude: float = -math.inf,
            camera_on_cpu: bool = False,
            image_on_cpu: bool = True,
            image_uint8: bool = False,
            async_caching: bool = False,
            skip_unused_depth: bool = False,
            view_balance: float = -1.0,
            view_balance_clip: Tuple[float, float] = (0.25, 4.0),
            view_balance_points: int = 60000,
            view_weight_mask_dir: str = "",
            view_weight_mask_clip: Tuple[float, float] = (0.25, 4.0),
            view_importance: str = "",
            view_importance_eps: float = 0.3,
    ) -> None:
        r"""Load dataset

            Args:
                path: the path to the dataset

                type: the dataset type

                view_balance: ★ 2026-11-08 依覆蓋度加權抽訓練視角（`internal/utils/view_balance.py`）。>= 0 開啟、值＝γ；
                    -1＝關（原本每個 epoch randperm，行為完全不變）。權重用 dataparser 的點雲（best1 系列＝本塊裁切的 init PLY）
                    與訓練相機算；w_v＝Σ_{p 在 v 畫面內} c(p)^-γ，除以平均後夾到 view_balance_clip。epoch 長度不變（有放回抽）。
                view_weight_mask_dir: ★ 2026-11-27 依「塊內計分像素比例」加權抽訓練視角（成本公式用在視角上：每一步不論視角都要
                    渲染整張，價值＝塊外遮罩 A 區（值 1）佔畫面的比例）。w_v＝A_v／平均，夾到 view_weight_mask_clip；與 view_balance 同開時相乘。
                    空字串＝關（原行為）。遮罩檔＝<dir>/<影像名>（同 metric block_mask_dir；0＝C 不計分、1＝A 塊內、2＝B 要透明）。
        """

        super().__init__()

        assert image_scale_factor == 1., f"specifying 'image_scale_factor' has not been implemented yet"

        if parser is None:
            parser = self.detect_dataset_type(path)
            print(f"Detected dataset type: {parser.__class__.__name__}")

        self.save_hyperparameters()

        self.camera_device = torch.device("cpu")
        self.image_device = torch.device("cpu")

    def set_device(self, device):
        if self.hparams["camera_on_cpu"] is False:
            self.camera_device = device
        if self.hparams["image_on_cpu"] is False:
            self.image_device = device

    @staticmethod
    def detect_dataset_type(path):
        if os.path.isdir(os.path.join(path, "sparse")) is True:
            from internal.dataparsers.colmap_dataparser import Colmap
            return Colmap()
        elif os.path.exists(os.path.join(path, "transforms_train.json")):
            from internal.dataparsers.blender_dataparser import Blender
            return Blender()
        elif os.path.exists(os.path.join(path, "intrinsics.txt")) and os.path.exists(os.path.join(path, "bbox.txt")):
            from internal.dataparsers.nsvf_dataparser import NSVF
            return NSVF()
        elif os.path.exists(os.path.join(path, "dataset.json")):
            from internal.dataparsers.nerfies_dataparser import Nerfies
            return Nerfies()
        else:
            raise ValueError("Can not detect dataset type, please specify via '--data.parser'")

    def setup(self, stage: str) -> None:
        from internal.utils.stage_timer import mark
        mark("資料 setup 開始")
        super().setup(stage)

        output_path = self.trainer.lightning_module.hparams["output_path"]

        # store global rank, will be used as the seed of the CacheDataLoader
        self.global_rank = self.trainer.global_rank

        dataparser = self.hparams["parser"].instantiate(path=self.hparams["path"], output_path=output_path, global_rank=self.global_rank)

        # load dataset
        self.dataparser_outputs = dataparser.get_outputs()
        mark("dataparser 完成（相機、影像清單、深度圖、遮罩）")
        if self.hparams.get("skip_unused_depth", False):
            self._skip_unused_depth()

        self.prune_extent = self.dataparser_outputs.camera_extent
        # add background sphere: https://github.com/graphdeco-inria/gaussian-splatting/issues/300#issuecomment-1756073909
        if self.hparams["add_background_sphere"] is True:
            # find the scene center and size
            if self.hparams["background_sphere_center"] == "points":
                scene_center = self.dataparser_outputs.point_cloud.xyz.mean(axis=0)
                scene_radius = np.percentile(np.linalg.norm(self.dataparser_outputs.point_cloud.xyz - scene_center, axis=-1), 99.9).item()
            else:
                scene_center = self.dataparser_outputs.train_set.cameras.camera_center.mean(dim=0)
                scene_radius_from_cameras = torch.norm(self.dataparser_outputs.train_set.cameras.camera_center - scene_center, dim=-1).max().item()

                scene_center = scene_center.numpy()
                radius_from_points = np.percentile(np.linalg.norm(self.dataparser_outputs.point_cloud.xyz - scene_center, axis=-1), 99.9).item()

                scene_radius = max(scene_radius_from_cameras, radius_from_points)
                scene_radius = scene_radius

            # build unit sphere points
            n_points = self.hparams["background_sphere_points"]
            samples = np.arange(n_points)
            y = 1 - (samples / float(n_points - 1)) * 2  # y goes from 1 to -1
            radius = np.sqrt(1 - y * y)  # radius at y
            phi = math.pi * (math.sqrt(5.) - 1.)  # golden angle in radians
            theta = phi * samples  # golden angle increment
            x = np.cos(theta) * radius
            z = np.sin(theta) * radius
            unit_sphere_points = np.concatenate([x[:, None], y[:, None], z[:, None]], axis=1)
            # build background sphere
            background_sphere_point_xyz = (unit_sphere_points * scene_radius * self.hparams["background_sphere_distance"]) + scene_center
            # simply delete those under min altitude
            # TODO: custom up direction
            background_sphere_point_xyz = background_sphere_point_xyz[background_sphere_point_xyz[:, -1] >= self.hparams["background_sphere_min_altitude"]]
            if self.hparams["background_sphere_color"] == "random":
                background_sphere_point_rgb = np.asarray(np.random.random(background_sphere_point_xyz.shape) * 255, dtype=np.uint8)
            else:
                background_sphere_point_rgb = np.ones(background_sphere_point_xyz.shape, dtype=np.uint8) * 255
            # add background sphere to scene
            self.dataparser_outputs.point_cloud.xyz = np.concatenate([self.dataparser_outputs.point_cloud.xyz, background_sphere_point_xyz], axis=0)
            self.dataparser_outputs.point_cloud.rgb = np.concatenate([self.dataparser_outputs.point_cloud.rgb, background_sphere_point_rgb], axis=0)
            # increase prune extent
            # TODO: resize scene_extent without changing lr
            self.prune_extent = scene_radius * self.hparams["background_sphere_distance"] * 1.0001

            print("added {} background sphere points, scene_center={}, scene_radius={}, rescale prune extent from {} to {}".format(background_sphere_point_xyz.shape, scene_center.tolist(), scene_radius, self.dataparser_outputs.camera_extent, self.prune_extent))

        # convert point cloud
        self.point_cloud = self.dataparser_outputs.point_cloud

        # write some files that SIBR_viewer required
        if self.global_rank == 0 and stage == "fit":
            # write appearance group id
            if self.dataparser_outputs.appearance_group_ids is not None:
                torch.save(
                    self.dataparser_outputs.appearance_group_ids,
                    os.path.join(output_path, "appearance_group_ids.pth"),
                )
                with open(os.path.join(output_path, "appearance_group_ids.json"), "w") as f:
                    json.dump(self.dataparser_outputs.appearance_group_ids, f, indent=4, ensure_ascii=False)

            # write cameras.json
            camera_to_world = torch.linalg.inv(
                torch.transpose(self.dataparser_outputs.train_set.cameras.world_to_camera, 1, 2)
            ).numpy()
            cameras = []
            for idx, image in enumerate(self.dataparser_outputs.train_set):
                image_name, _, _, camera, _ = image
                cameras.append({
                    'id': idx,
                    'img_name': image_name,
                    'width': int(camera.width),
                    'height': int(camera.height),
                    'position': camera_to_world[idx, :3, 3].tolist(),
                    'rotation': [x.tolist() for x in camera_to_world[idx, :3, :3]],
                    'fy': float(camera.fy),
                    'fx': float(camera.fx),
                    'cx': camera.cx.item(),
                    'cy': camera.cy.item(),
                    'time': camera.time.item() if camera.time is not None else None,
                    'appearance_id': camera.appearance_id.item() if camera.appearance_id is not None else None,
                    'normalized_appearance_id': camera.normalized_appearance_id.item() if camera.normalized_appearance_id is not None else None,
                })
            with open(os.path.join(output_path, "cameras.json"), "w") as f:
                json.dump(cameras, f, indent=4, ensure_ascii=False)

            # save input point cloud to ply file
            store_ply(
                os.path.join(output_path, "input.ply"),
                xyz=self.dataparser_outputs.point_cloud.xyz,
                rgb=self.dataparser_outputs.point_cloud.rgb,
            )

            # write cfg_args
            try:
                with open(os.path.join(output_path, "cfg_args"), "w") as f:
                    f.write("Namespace(sh_degree={}, white_background={}, source_path='{}', images='images', eval=True, resolution=1, data_device='cpu')".format(
                        self.trainer.lightning_module.hparams["gaussian"].sh_degree,
                        True if torch.all(self.trainer.lightning_module.background_color == 1.) else False,
                        self.hparams["path"],
                    ))
            except:
                pass

    def train_dataloader(self) -> TRAIN_DATALOADERS:
        from internal.utils.stage_timer import mark
        mark("train_dataloader 開始（建 Dataset、算抽樣權重）")
        return CacheDataLoader(
            Dataset(
                self.dataparser_outputs.train_set,
                undistort_image=self.hparams["undistort_image"],
                camera_device=self.camera_device,
                image_device=self.image_device,
                image_uint8=self.hparams["image_uint8"],
            ),
            max_cache_num=self.hparams["train_max_num_images_to_cache"],
            shuffle=True,
            seed=torch.initial_seed() + self.global_rank,  # seed with global rank
            num_workers=self.hparams["num_workers"],
            distributed=self.hparams["distributed"],
            world_size=self.trainer.world_size,
            global_rank=self.trainer.global_rank,
            async_caching=self.hparams["async_caching"],
            view_weights=self._view_importance_or_balance(),
        )

    def _view_importance_or_balance(self):
        """★ 2026-11-29 view_importance（g／gc）=> 動態的不偏重要性抽樣（internal/utils/view_importance.py；loss 由 training_step 乘 1/(N p)）；
        空字串＝關 => 照舊 view_balance／view_weight_mask（都關＝原行為）。兩者不能同開（重要性抽樣要自己決定 p 才能不偏）。"""
        mode = str(self.hparams.get("view_importance", "") or "")
        if not mode:
            return self._view_balance_weights()
        if self._view_balance_weights() is not None:
            raise ValueError("view_importance 不能和 view_balance／view_weight_mask_dir 同開")
        if self.hparams["distributed"]:
            raise NotImplementedError("view_importance 不支援多卡")
        from internal.utils import view_importance as _vi
        vi = _vi.ViewImportance(self.dataparser_outputs.train_set.image_names, mode=mode, eps=float(self.hparams.get("view_importance_eps", 0.3)))
        _vi.CURRENT = vi
        print(f"[view-is] ✅ 不偏重要性抽樣：{mode}（{'p ∝ |g|/sqrt(c)' if mode == 'gc' else 'p ∝ |g|'}），{vi.N} 個訓練視角、均勻混合 {vi.eps:g}", flush=True)
        return vi

    def _view_balance_weights(self):
        """view_balance >= 0 及／或 view_weight_mask_dir => 訓練視角的抽樣權重（說明見 __init__）；都關 => None（原行為）。"""
        w_cov = self._view_balance_weights_cov()
        w_msk = self._view_weight_mask()
        if w_cov is None:
            return w_msk
        return w_cov if w_msk is None else w_cov * w_msk

    def _view_weight_mask(self):
        """★ 2026-11-27 見 __init__ 的 view_weight_mask_dir。"""
        d = str(self.hparams.get("view_weight_mask_dir", "") or "")
        if not d:
            return None
        if self.hparams["distributed"]:
            print("⚠⚠ [view-weight-mask] 分散式訓練沒實作 => 不生效", flush=True)
            return None
        import os
        from PIL import Image
        names = self.dataparser_outputs.train_set.image_names
        fr, miss = [], 0
        for n in names:
            p = os.path.join(d, os.path.basename(str(n)))
            if not os.path.exists(p):
                miss += 1; fr.append(float("nan")); continue
            m = np.asarray(Image.open(p))
            fr.append(float((m == 1).mean()))
        fr = torch.tensor(fr, dtype=torch.float32)
        ok = torch.isfinite(fr)
        if not bool(ok.any()):
            print(f"⚠⚠ [view-weight-mask] {d} 一張遮罩都找不到 => 照原本均勻抽", flush=True)
            return None
        fr = torch.where(ok, fr, fr[ok].mean())                       # 沒遮罩的視角給平均（中性）
        lo, hi = tuple(self.hparams.get("view_weight_mask_clip", (0.25, 4.0)))
        w = (fr / fr.mean().clamp_min(1e-6)).clamp(lo, hi)
        q = torch.quantile(fr, torch.tensor([0.1, 0.5, 0.9])).tolist()
        print(f"[view-weight-mask] ✅ {len(names)} 台訓練相機（缺遮罩 {miss}）：塊內計分比例 p10/p50/p90 {q[0]:.3f}/{q[1]:.3f}/{q[2]:.3f}｜"
              f"權重 {float(w.min()):.2f}～{float(w.max()):.2f}（夾 {lo}～{hi}；夾到下限 {int((w <= lo).sum())} 台）｜"
              f"有效視角數 {float(w.sum() ** 2 / (w ** 2).sum()):.0f}／{len(w)}", flush=True)
        return w

    def _view_balance_weights_cov(self):
        gam = float(self.hparams.get("view_balance", -1.0))
        if gam < 0:
            return None
        if self.hparams["distributed"]:
            print("⚠⚠ [view-balance] 分散式訓練沒實作 => 不生效（照原本 randperm）", flush=True)
            return None
        cams = self.dataparser_outputs.train_set.cameras
        pc = self.dataparser_outputs.point_cloud
        w, st = coverage_view_weights(cams, pc.xyz if pc is not None else np.zeros((0, 3)), gamma=gam,
                                      clip=tuple(self.hparams.get("view_balance_clip", (0.25, 4.0))),
                                      n_points=int(self.hparams.get("view_balance_points", 60000)))
        if not st.get("ok"):
            print(f"⚠⚠ [view-balance] 拿不到權重（{st.get('reason')}）=> 照原本均勻抽", flush=True)
            return None
        names = self.dataparser_outputs.train_set.image_names
        top = torch.argsort(w, descending=True)[:3].tolist()
        print(f"[view-balance] ✅ γ={gam:g}、夾 {tuple(self.hparams.get('view_balance_clip'))}：{len(w)} 台訓練相機、點雲抽 {st['n_points']:,} 點"
              f"（被看到 {st['seen_points']:,}；每點在畫面內的相機數中位 {st['c_median']:.0f}）｜有效視角數 {st['ess']:.0f}／{len(w)}、"
              f"權重 {st['w_min']:.2f}～{st['w_max']:.2f}（夾到下限 {st['n_clip_lo']} 台、上限 {st['n_clip_hi']} 台、畫面內沒有點 {st['zero_view']} 台）｜"
              f"最重 {', '.join(f'{names[i]}={float(w[i]):.2f}' for i in top)}", flush=True)
        return w

    def test_dataloader(self) -> EVAL_DATALOADERS:
        if self.hparams["val_on_train"] is True:
            image_set = self.dataparser_outputs.train_set
        else:
            image_set = self.dataparser_outputs.test_set
        return CacheDataLoader(
            Dataset(
                image_set,
                undistort_image=self.hparams["undistort_image"],
                camera_device=self.camera_device,
                image_device=self.image_device,
                image_uint8=self.hparams["image_uint8"],
            ),
            max_cache_num=self.hparams["test_max_num_images_to_cache"],
            shuffle=False,
            num_workers=self.hparams["num_workers"],
        )

    def val_dataloader(self) -> EVAL_DATALOADERS:
        if self.hparams["val_on_train"] is True:
            image_set = self.dataparser_outputs.train_set
        else:
            image_set = self.dataparser_outputs.val_set
        return CacheDataLoader(
            Dataset(
                image_set,
                undistort_image=self.hparams["undistort_image"],
                camera_device=self.camera_device,
                image_device=self.image_device,
                image_uint8=self.hparams["image_uint8"],
            ),
            max_cache_num=self.hparams["val_max_num_images_to_cache"],
            shuffle=False,
            num_workers=self.hparams["num_workers"],
        )

    def _skip_unused_depth(self):
        """（2026-09-17）深度 loss 權重恆為 0 時不載入 GT 深度圖。

        訓練逐位元不變：深度只有 metric 在讀，訓練時權重 0 整段跳過，GT 是 None 時回傳 0。
        會變的只有 val 的 d_reg 紀錄（變 0，連帶 val/loss）；最佳 ckpt 是按 PSNR 挑，不受影響。
        每張 1920x1080 float32 深度 8.3 MB => b6（548 台）約省 4.5 GB RAM。
        """
        try:
            m = self.trainer.lightning_module.metric
            w = getattr(getattr(m, "config", None), "depth_loss_weight", None)
        except Exception as e:
            print(f"⚠⚠ [depth] skip_unused_depth：讀不到 metric 的深度權重（{type(e).__name__}）=> 照常載入", flush=True)
            return
        if w is None:
            print("[depth] skip_unused_depth：這個 metric 沒有 depth_loss_weight => 照常載入", flush=True)
            return
        if float(getattr(w, "init", 1.0)) != 0.0:
            print(f"[depth] skip_unused_depth：深度權重 init={w.init} 不為 0 => 照常載入", flush=True)
            return
        if bool(getattr(getattr(m, "config", None), "depth_support", False)):
            print("[depth] skip_unused_depth：metric 開了 depth_support（多視角深度支撐要讀單目深度）=> 照常載入", flush=True)
            return
        if float(getattr(getattr(m, "config", None), "depth_see_through_reg", 0.0) or 0.0) > 0:
            print("[depth] skip_unused_depth：metric 開了 depth_see_through（單側「不能看穿」要讀單目深度）=> 照常載入", flush=True)
            return
        if float(getattr(getattr(m, "config", None), "depth_cap_reg", 0.0) or 0.0) > 0:
            print("[depth] skip_unused_depth：metric 開了 depth_cap（逐貢獻深度上限要讀先驗深度）=> 照常載入", flush=True)
            return
        # 2026-11-03：補洞放點在 density controller，也要讀單目深度（找洞與看穿、放點深度）。
        #   沒這條時「只開補洞、不開閘門」會被清掉深度 => _hole_fill 只印一次 ⚠⚠ 然後整個跑次都不補。
        _dc = getattr(self.trainer.lightning_module, "density_controller", None)
        if float(getattr(getattr(_dc, "config", None), "hole_fill_frac", 0.0) or 0.0) > 0:
            print("[depth] skip_unused_depth：density 開了補洞放點（要讀單目深度）=> 照常載入", flush=True)
            return
        n = 0
        for name in ("train_set", "val_set", "test_set"):
            s = getattr(self.dataparser_outputs, name, None)
            if s is None or getattr(s, "extra_data", None) is None:
                continue
            n += sum(1 for x in s.extra_data if x is not None)
            s.extra_data = [None] * len(s.extra_data)
        print(f"[depth] ✅ skip_unused_depth：深度權重恆為 0 => 不載入 {n:,} 張深度圖"
              f"（訓練逐位元不變；val 的 d_reg 會記成 0）", flush=True)

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        if batch[1][1].dtype != torch.uint8:
            return batch

        camera, image_info, extra_data = batch
        image_name, gt_image, masked_pixels = image_info

        # ⚠ 2026-09-17 實測：GPU 上 float32 / 255 與原本 CPU 的 float64 路徑在 256 個值裡有 126 個差 1 ulp
        #   => 先在 float64 除、再轉回相機 dtype，才與 float 快取逐位元相同（256/256、真實影像 141/141）
        gt_image = (gt_image.to(torch.float64) / 255.).to(camera.R.dtype)

        return camera, (image_name, gt_image, masked_pixels), extra_data
