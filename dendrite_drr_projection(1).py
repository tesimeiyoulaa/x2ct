"""
================================================================================
枝晶DRR正交投影生成 — 基于plastimatch
================================================================================

基于 2_multi100.py 的验证过的逻辑, 改造为枝晶数据的正交投影版本.
每帧生成0°和90°两个正交角度的DRR投影图.

输入: tiff_to_mha.py 输出的 MHA 体数据
输出: 每帧两张投影图 (PNG + float32 NPY)

使用:
    # 单帧测试
    python dendrite_drr_projection.py --frame 01800

    # 批量处理
    python dendrite_drr_projection.py --all

    # 自定义角度
    python dendrite_drr_projection.py --frame 01800 --angles 0 90 45 135

依赖:
    plastimatch (已安装: /usr/bin/plastimatch)
    numpy, cv2, matplotlib, tifffile
================================================================================
"""

import os
import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from subprocess import check_output as qx
import glob
import argparse
import logging
import SimpleITK as sitk


# ============================================================
# 配置
# ============================================================
class DRRConfig:
    """DRR投影配置"""

    def __init__(self):
        # --- 路径 ---
        self.mha_input_dir = '/home/dh524/data/dendrite_tiff/mha_volumes'
        self.projection_output_dir = '/home/dh524/data/dendrite_tiff/drr_projections'
        self.plastimatch_path = '/usr/bin/plastimatch'

        # --- 投影角度 ---
        # 正交角度对: (angle1, angle2)
        # 0° = 正面 (沿Y负方向看), 90° = 侧面 (沿X正方向看)
        self.angle_pairs = [(0.0, 90.0)]

        # --- plastimatch DRR 参数 ---
        # SAD: Source-to-Axis Distance (光源到旋转中心的距离, mm)
        # SID: Source-to-Image Distance (光源到检测器的距离, mm)
        # 对于同步辐射Tomoscopy, 实际是平行束, 但plastimatch用锥形束模拟
        # SAD设很大值可近似平行束
        self.sad = 10000.0          # mm, 大值近似平行束
        self.sid = 10500.0          # mm, SAD + 检测器距离

        # 检测器参数
        self.detector_resolution = (528, 528)   # 像素数 (行, 列)
        # 检测器物理尺寸 (mm): 需要覆盖整个样品
        # 样品尺寸: 528 * 0.00275 = 1.452 mm, 280 * 0.00275 = 0.77 mm
        # 检测器需要大于样品投影尺寸, 加一些余量
        self.detector_size_mm = (1.85, 1.5)      # mm (高, 宽)

        # DRR算法
        self.algorithm = 'uniform'  # 'uniform' 或 'exact'

        # --- 帧范围 ---
        self.frame_start = 1680
        self.frame_end = 1800

        # --- 输出 ---
        self.save_png = True
        self.save_npy = True
        self.save_raw_pfm = False   # 是否保留原始PFM文件
        self.save_preview = True    # 是否保存预览图


# ============================================================
# 工具函数 (来自 2_multi100.py)
# ============================================================

def array2string(ndarray):
    """将numpy数组转为空格分隔的字符串 (plastimatch参数格式)"""
    ret = " ".join(str(i) for i in ndarray)
    return ret


def angle_to_normal_vector(angle_deg):
    """
    将角度（度）转换为投影方向法向量

    坐标系约定 (与plastimatch一致):
      X轴: 左右
      Y轴: 前后
      Z轴: 上下 (枝晶生长方向)

    角度定义:
      0°:  法向量 (1, 0, 0) — 沿X轴正方向看 (侧面)
      90°: 法向量 (0, 1, 0) — 沿Y轴正方向看 (正面)

    注: plastimatch的--nrm参数定义的是投影平面的法向量,
    即X射线传播方向.
    """
    angle_rad = np.radians(angle_deg)
    normal_x = round(np.cos(angle_rad), 6)
    normal_y = round(np.sin(angle_rad), 6)
    normal_z = 0.0
    return [normal_x, normal_y, normal_z]


def get_center(origin, size, spacing):
    """计算体数据的等中心 (isocenter) 世界坐标"""
    origin = np.array(origin, dtype=float)
    size = np.array(size, dtype=float)
    spacing = np.array(spacing, dtype=float)
    center = origin + (size - 1) / 2.0 * spacing
    return center


def savepng(pfm_filename, output_png_path):
    """
    将plastimatch输出的PFM文件转换为PNG

    PFM是float格式, 需要归一化到uint8
    """
    raw_data = cv2.imread(pfm_filename, cv2.IMREAD_UNCHANGED)
    if raw_data is None:
        raise IOError(f"无法读取PFM文件: {pfm_filename}")

    max_value = raw_data.max()
    if max_value == 0:
        raise ValueError(f"空投影 (全零): {pfm_filename}")

    # 归一化到 [0, 255]
    im = (raw_data / max_value * 255).astype(np.uint8)

    # 保存为灰度PNG
    cv2.imwrite(output_png_path, im)

    return raw_data  # 返回原始float数据用于保存NPY


# ============================================================
# 主投影类
# ============================================================

class DendriteDRRProjector:
    """枝晶DRR投影生成器"""

    def __init__(self, config: DRRConfig):
        self.config = config
        self.logger = self._setup_logger()

        # 验证plastimatch
        if not os.path.exists(config.plastimatch_path):
            raise FileNotFoundError(
                f"plastimatch未找到: {config.plastimatch_path}\n"
                f"请运行: sudo apt install plastimatch"
            )

        os.makedirs(config.projection_output_dir, exist_ok=True)

    def _setup_logger(self):
        logger = logging.getLogger('dendrite_drr')
        logger.setLevel(logging.INFO)
        logger.handlers.clear()

        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)

        return logger

    def _read_mha_metadata(self, mha_path):
        """读取MHA文件的空间元数据"""
        img = sitk.ReadImage(mha_path)
        origin = np.array(img.GetOrigin())
        size = np.array(img.GetSize())
        spacing = np.array(img.GetSpacing())
        center = get_center(origin, size, spacing)
        return origin, size, spacing, center

    def project_single_frame(self, frame_num: str):
        """
        对单帧MHA文件生成正交DRR投影

        Parameters
        ----------
        frame_num : str
            帧编号, 如 '01800'
        """
        # --- 定位MHA文件 ---
        mha_dir = os.path.join(self.config.mha_input_dir, f'frame_{frame_num}')
        mha_path = os.path.join(mha_dir, 'volume.mha')

        if not os.path.exists(mha_path):
            raise FileNotFoundError(
                f"MHA文件不存在: {mha_path}\n"
                f"请先运行: python tiff_to_mha.py --frame {frame_num}"
            )

        # --- 读取元数据 ---
        origin, size, spacing, center = self._read_mha_metadata(mha_path)
        self.logger.info(f"  MHA: size={size}, spacing={spacing}")
        self.logger.info(f"  Isocenter: {center}")

        # --- 创建输出目录 ---
        output_dir = os.path.join(self.config.projection_output_dir, f'frame_{frame_num}')
        os.makedirs(output_dir, exist_ok=True)

        # --- 生成每对正交投影 ---
        all_projections = {}

        for angle1, angle2 in self.config.angle_pairs:
            for angle in [angle1, angle2]:
                angle_label = f"{angle:05.1f}"

                # 检查是否已存在
                png_path = os.path.join(output_dir, f'proj_angle{angle_label}.png')
                if os.path.exists(png_path):
                    self.logger.info(f"  角度 {angle:.1f}° 已存在, 跳过")
                    continue

                self.logger.info(f"  生成投影: {angle:.1f}°...")

                # 计算法向量
                normal_vector = angle_to_normal_vector(angle)
                self.logger.info(f"    法向量: {normal_vector}")

                # 记录执行前的PFM文件
                before_pfm = set(glob.glob(f"{output_dir}/*.pfm"))

                # 构建plastimatch命令
                output_prefix = os.path.join(output_dir, f'temp_proj_{int(angle):03d}')

                cmd_str = (
                    f'{self.config.plastimatch_path} drr '
                    f'--algorithm={self.config.algorithm} '
                    f'--nrm="{array2string(normal_vector)}" '
                    f'--sad={self.config.sad} '
                    f'--sid={self.config.sid} '
                    f'--detector-size="{self.config.detector_size_mm[1]} {self.config.detector_size_mm[0]}" '
                    f'--dim="{self.config.detector_resolution[1]} {self.config.detector_resolution[0]}" '
                    f'--isocenter="{array2string(center)}" '
                    f'--input="{mha_path}" '
                    f'--output-format=pfm '
                    f'--output="{output_prefix}"'
                )

                # 执行plastimatch
                try:
                    output = qx(cmd_str, shell=True, timeout=120)
                    self.logger.info(f"    plastimatch 执行完成")
                except Exception as e:
                    self.logger.error(f"    plastimatch 执行失败: {e}")
                    self.logger.error(f"    命令: {cmd_str}")
                    continue

                # 查找新生成的PFM文件
                after_pfm = set(glob.glob(f"{output_dir}/*.pfm"))
                new_pfm = after_pfm - before_pfm

                pfm_file = None
                if new_pfm:
                    pfm_file = list(new_pfm)[0]
                    self.logger.info(f"    找到PFM: {os.path.basename(pfm_file)}")
                else:
                    # 尝试搜索可能的文件名
                    search_patterns = [
                        f"{output_prefix}*.pfm",
                        f"{output_dir}/temp_proj_{int(angle):03d}*.pfm",
                    ]
                    for pattern in search_patterns:
                        matches = glob.glob(pattern)
                        new_matches = [f for f in matches if f not in before_pfm]
                        if new_matches:
                            pfm_file = new_matches[0]
                            break

                if pfm_file is None:
                    self.logger.error(f"    未找到角度 {angle:.1f}° 的PFM文件")
                    self.logger.error(f"    目录内容: {os.listdir(output_dir)}")
                    continue

                # 转换PFM → PNG + NPY
                try:
                    raw_data = savepng(pfm_file, png_path)
                    self.logger.info(f"    保存PNG: {os.path.basename(png_path)}")

                    # 保存float32 NPY (模型输入用)
                    if self.config.save_npy:
                        npy_path = os.path.join(output_dir, f'proj_angle{angle_label}.npy')
                        np.save(npy_path, raw_data.astype(np.float32))

                    all_projections[angle] = raw_data

                except Exception as e:
                    self.logger.error(f"    PFM转换失败: {e}")

                # 清理临时PFM文件
                if not self.config.save_raw_pfm and pfm_file and os.path.exists(pfm_file):
                    os.remove(pfm_file)

        # --- 生成预览图 ---
        if self.config.save_preview and all_projections:
            self._save_preview(all_projections, frame_num, output_dir)

        return all_projections

    def _save_preview(self, projections: dict, frame_num: str, output_dir: str):
        """保存投影预览图"""
        n = len(projections)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 7))
        if n == 1:
            axes = [axes]

        for ax, (angle, data) in zip(axes, sorted(projections.items())):
            ax.imshow(data, cmap='gray')
            ax.set_title(f'Frame {frame_num} - {angle:.1f}°', fontsize=14)
            ax.axis('off')

        plt.tight_layout()
        preview_path = os.path.join(output_dir, 'preview.png')
        plt.savefig(preview_path, dpi=150)
        plt.close()
        self.logger.info(f"  预览图: {preview_path}")

    def project_batch(self, frame_list: list):
        """批量处理多帧"""
        total = len(frame_list)
        self.logger.info(f"\n{'=' * 60}")
        self.logger.info(f"批量DRR投影: {total} 帧")
        self.logger.info(f"角度对: {self.config.angle_pairs}")
        self.logger.info(f"检测器: {self.config.detector_resolution}")
        self.logger.info(f"{'=' * 60}")

        t_total = time.time()
        success = 0
        failed = []

        for i, frame_num in enumerate(frame_list):
            self.logger.info(f"\n[{i + 1}/{total}] frame_{frame_num}")
            t0 = time.time()

            try:
                self.project_single_frame(frame_num)
                success += 1
            except Exception as e:
                self.logger.error(f"  错误: {e}")
                failed.append(frame_num)

            elapsed = time.time() - t0
            self.logger.info(f"  耗时: {elapsed:.1f}s")

        elapsed_total = time.time() - t_total
        self.logger.info(f"\n{'=' * 60}")
        self.logger.info(f"批量投影完成")
        self.logger.info(f"  成功: {success}/{total}")
        if failed:
            self.logger.info(f"  失败: {failed}")
        self.logger.info(f"  总耗时: {elapsed_total:.0f}s ({elapsed_total / max(total, 1):.1f}s/帧)")
        self.logger.info(f"  输出: {self.config.projection_output_dir}")


# ============================================================
# 命令行入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='枝晶DRR正交投影生成')
    parser.add_argument('--frame', type=str, default=None,
                        help='帧编号 (如 01800)')
    parser.add_argument('--all', action='store_true',
                        help='处理全部帧')
    parser.add_argument('--angles', nargs='+', type=float, default=None,
                        help='自定义角度列表 (如 --angles 0 90 45 135)')
    parser.add_argument('--input-dir', type=str, default=None,
                        help='自定义MHA输入目录')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='自定义投影输出目录')

    args = parser.parse_args()

    # 配置
    config = DRRConfig()

    if args.input_dir:
        config.mha_input_dir = args.input_dir
    if args.output_dir:
        config.projection_output_dir = args.output_dir

    # 自定义角度
    if args.angles:
        if len(args.angles) % 2 != 0:
            print("错误: 角度数量必须是偶数 (每对正交角度)")
            return
        pairs = []
        for i in range(0, len(args.angles), 2):
            pairs.append((args.angles[i], args.angles[i + 1]))
        config.angle_pairs = pairs

    # 创建投影器
    projector = DendriteDRRProjector(config)

    # 确定帧列表
    if args.frame:
        print(f"处理单帧: {args.frame}")
        projector.project_single_frame(args.frame)

    elif args.all:
        # 扫描MHA目录找所有帧
        frame_dirs = sorted([
            d for d in os.listdir(config.mha_input_dir)
            if d.startswith('frame_') and os.path.isdir(
                os.path.join(config.mha_input_dir, d))
        ])

        frame_nums = []
        for d in frame_dirs:
            num_str = d.replace('frame_', '')
            try:
                num = int(num_str)
                if config.frame_start <= num <= config.frame_end:
                    frame_nums.append(num_str)
            except ValueError:
                continue

        if not frame_nums:
            print(f"在 {config.mha_input_dir} 中未找到帧目录")
            return

        projector.project_batch(frame_nums)

    else:
        print("默认处理 frame_01800")
        projector.project_single_frame('01800')

    print(f"\n完成! 输出: {config.projection_output_dir}")


if __name__ == '__main__':
    main()
