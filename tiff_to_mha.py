"""
================================================================================
TIFF → MHA 格式转换器
================================================================================

将 volume_cleaning.py 输出的 float32 TIFF 体数据转换为 MHA 格式,
供 plastimatch DRR 投影使用.

MHA文件包含体数据 + 空间元数据 (origin, spacing, direction),
plastimatch 需要这些信息来正确计算投影几何.

输入:  volume_diff_positive.tif (float32, [0,1], shape: D×H×W)
输出:  volume.mha (同样数据 + 空间元数据)

使用:
    # 转换单帧
    python tiff_to_mha.py --frame 01800

    # 转换全部帧
    python tiff_to_mha.py --all

    # 自定义体素尺寸 (微米)
    python tiff_to_mha.py --frame 01800 --spacing 3.5

依赖:
    pip install SimpleITK tifffile numpy
================================================================================
"""

import numpy as np
import tifffile
import SimpleITK as sitk
import os
import sys
import argparse
import time


# ============================================================
# 配置
# ============================================================
class ConvertConfig:
    """转换配置"""

    def __init__(self):
        # 输入: volume_cleaning.py 的输出目录
        self.clean_volumes_dir = '/home/dh524/data/dendrite_tiff/clean_volumes'

        # 输出: MHA文件存放目录
        self.mha_output_dir = '/home/dh524/data/dendrite_tiff/mha_volumes'

        # 要转换的TIFF文件名 (volume_cleaning.py输出的)
        self.tiff_filename = 'volume_diff_positive.tif'

        # 输出MHA文件名
        self.mha_filename = 'volume.mha'

        # --- 体素空间参数 ---
        # AG10 Tomoscopy数据的体素尺寸 (单位: mm)
        # 如果你知道确切的体素尺寸, 在这里修改
        # 典型同步辐射Tomoscopy分辨率: 2-5 μm = 0.002-0.005 mm
        self.voxel_spacing_mm = 0.00275  # 3.5 μm, 根据实际修改

        # 原点: 设为体数据中心在世界坐标的位置
        # plastimatch的isocenter会基于此计算
        # 设为(0,0,0)表示体数据中心在世界原点
        self.origin_at_center = True

        # --- 灰度映射 ---
        # plastimatch DRR期望输入类似CT的HU值
        # float32 [0,1] → 映射到合理的衰减系数范围
        self.rescale_to_hu = True
        self.hu_min = 0.0        # 背景/液相 (0 in tiff → 0)
        self.hu_max = 1000.0     # 最大信号 (1 in tiff → 1000)
        # 注: diff_positive数据中 0=背景/液相, 正值=枝晶信号
        # 背景必须映射到0, 否则DRR射线积分被巨大的负背景值淹没
        # 枝晶信号(~0.05-0.2)映射到 50~200, 在DRR中产生清晰对比度

        # --- 帧范围 ---
        self.frame_start = 1680
        self.frame_end = 1800


# ============================================================
# 转换器
# ============================================================
class TiffToMhaConverter:
    """TIFF → MHA 格式转换器"""

    def __init__(self, config: ConvertConfig):
        self.config = config
        os.makedirs(config.mha_output_dir, exist_ok=True)

    def convert_single_frame(self, frame_num: str) -> str:
        """
        转换单帧 TIFF → MHA

        Parameters
        ----------
        frame_num : str
            帧编号, 如 '01800'

        Returns
        -------
        mha_path : str
            输出MHA文件的完整路径
        """
        # --- 1. 定位输入文件 ---
        frame_dir = os.path.join(self.config.clean_volumes_dir, f'frame_{frame_num}')
        tiff_path = os.path.join(frame_dir, self.config.tiff_filename)

        if not os.path.exists(tiff_path):
            raise FileNotFoundError(
                f"TIFF文件不存在: {tiff_path}\n"
                f"请先运行 volume_cleaning.py --frame {frame_num} --mode diff_positive"
            )

        # --- 2. 读取TIFF ---
        print(f"  读取: {tiff_path}")
        volume = tifffile.imread(tiff_path)

        # 验证数据
        assert volume.ndim == 3, f"期望3D数据, 实际维度: {volume.ndim}"
        D, H, W = volume.shape
        print(f"  形状: {volume.shape} (D={D}, H={H}, W={W})")
        print(f"  类型: {volume.dtype}")
        print(f"  值域: [{volume.min():.4f}, {volume.max():.4f}]")

        # --- 3. 灰度映射 ---
        if self.config.rescale_to_hu:
            hu_min = self.config.hu_min
            hu_max = self.config.hu_max
            volume_mapped = volume.astype(np.float64) * (hu_max - hu_min) + hu_min
            print(f"  灰度映射: [0,1] → [{hu_min:.0f}, {hu_max:.0f}] HU")
            print(f"  映射后值域: [{volume_mapped.min():.1f}, {volume_mapped.max():.1f}]")
        else:
            volume_mapped = volume.astype(np.float64)

        # --- 4. 构建 SimpleITK Image ---
        # SimpleITK 使用 (X, Y, Z) 的约定, 而 numpy 是 (Z, Y, X)
        # tifffile 读入的数据 shape 为 (D, H, W) = (Z_slices, Y_rows, X_cols)
        # SimpleITK 的 GetImageFromArray 期望 numpy array 的 shape 为 (Z, Y, X)
        # 这正好和我们的数据布局一致, 不需要转置
        sitk_image = sitk.GetImageFromArray(volume_mapped)

        # --- 5. 设置空间元数据 ---
        spacing_mm = self.config.voxel_spacing_mm
        spacing = (spacing_mm, spacing_mm, spacing_mm)  # (X, Y, Z) spacing in mm
        sitk_image.SetSpacing(spacing)

        if self.config.origin_at_center:
            # 设置原点使体数据中心位于世界坐标 (0, 0, 0)
            # SimpleITK origin 对应第一个体素的世界坐标
            # origin = -0.5 * (size - 1) * spacing
            origin_x = -0.5 * (W - 1) * spacing_mm
            origin_y = -0.5 * (H - 1) * spacing_mm
            origin_z = -0.5 * (D - 1) * spacing_mm
            origin = (origin_x, origin_y, origin_z)
        else:
            origin = (0.0, 0.0, 0.0)

        sitk_image.SetOrigin(origin)

        # 方向余弦矩阵 (单位矩阵 = 无旋转)
        direction = (1.0, 0.0, 0.0,
                     0.0, 1.0, 0.0,
                     0.0, 0.0, 1.0)
        sitk_image.SetDirection(direction)

        print(f"  Spacing: {spacing} mm")
        print(f"  Origin: ({origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}) mm")

        # --- 6. 保存 MHA ---
        output_frame_dir = os.path.join(self.config.mha_output_dir, f'frame_{frame_num}')
        os.makedirs(output_frame_dir, exist_ok=True)
        mha_path = os.path.join(output_frame_dir, self.config.mha_filename)

        # 使用 float32 精度保存 (减小文件大小, 精度足够)
        sitk_image = sitk.Cast(sitk_image, sitk.sitkFloat32)
        sitk.WriteImage(sitk_image, mha_path, useCompression=True)

        file_size_mb = os.path.getsize(mha_path) / (1024 * 1024)
        print(f"  保存: {mha_path} ({file_size_mb:.1f} MB)")

        # --- 7. 验证: 回读检查 ---
        verify_image = sitk.ReadImage(mha_path)
        verify_array = sitk.GetArrayFromImage(verify_image)

        assert verify_array.shape == volume.shape, \
            f"验证失败: 形状不匹配 {verify_array.shape} != {volume.shape}"
        assert verify_image.GetSpacing() == spacing, \
            f"验证失败: Spacing不匹配 {verify_image.GetSpacing()} != {spacing}"
        assert verify_image.GetOrigin() == origin, \
            f"验证失败: Origin不匹配 {verify_image.GetOrigin()} != {origin}"

        print(f"  验证通过 ✓")

        return mha_path

    def convert_batch(self, frame_list: list):
        """批量转换"""
        total = len(frame_list)
        print(f"\n批量转换: {total} 帧")
        print(f"输入目录: {self.config.clean_volumes_dir}")
        print(f"输出目录: {self.config.mha_output_dir}")

        t0 = time.time()
        success = 0
        failed = []

        for i, frame_num in enumerate(frame_list):
            print(f"\n[{i+1}/{total}] frame_{frame_num}")
            try:
                self.convert_single_frame(frame_num)
                success += 1
            except Exception as e:
                print(f"  错误: {e}")
                failed.append(frame_num)

        elapsed = time.time() - t0
        print(f"\n{'=' * 60}")
        print(f"批量转换完成")
        print(f"  成功: {success}/{total}")
        print(f"  失败: {len(failed)} {failed if failed else ''}")
        print(f"  耗时: {elapsed:.1f}s ({elapsed/total:.1f}s/帧)")
        print(f"  输出: {self.config.mha_output_dir}")


# ============================================================
# 辅助: 打印MHA文件信息 (调试用)
# ============================================================
def inspect_mha(mha_path: str):
    """读取并打印MHA文件的完整元数据"""
    print(f"\n{'=' * 60}")
    print(f"MHA文件检查: {mha_path}")
    print(f"{'=' * 60}")

    img = sitk.ReadImage(mha_path)
    arr = sitk.GetArrayFromImage(img)

    print(f"  Size (sitk):    {img.GetSize()}")         # (X, Y, Z)
    print(f"  Shape (numpy):  {arr.shape}")              # (Z, Y, X)
    print(f"  Spacing:        {img.GetSpacing()} mm")
    print(f"  Origin:         {img.GetOrigin()} mm")
    print(f"  Direction:      {img.GetDirection()}")
    print(f"  Pixel type:     {img.GetPixelIDTypeAsString()}")
    print(f"  Value range:    [{arr.min():.2f}, {arr.max():.2f}]")
    print(f"  Non-zero:       {(arr != 0).sum()} / {arr.size} "
          f"({(arr != 0).sum() / arr.size * 100:.1f}%)")

    # 计算plastimatch需要的isocenter
    origin = np.array(img.GetOrigin())
    size = np.array(img.GetSize())
    spacing = np.array(img.GetSpacing())
    center = origin + (size - 1) / 2.0 * spacing

    print(f"\n  Isocenter (for plastimatch):")
    print(f"    {center[0]:.4f} {center[1]:.4f} {center[2]:.4f} mm")

    return img, arr


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='TIFF → MHA 格式转换')
    parser.add_argument('--frame', type=str, default=None,
                        help='帧编号 (如 01800)')
    parser.add_argument('--all', action='store_true',
                        help='转换全部帧')
    parser.add_argument('--spacing', type=float, default=None,
                        help='体素尺寸 (μm), 如 3.5')
    parser.add_argument('--inspect', type=str, default=None,
                        help='检查MHA文件元数据')
    parser.add_argument('--input-dir', type=str, default=None,
                        help='自定义输入目录')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='自定义输出目录')
    parser.add_argument('--tiff-name', type=str, default=None,
                        help='自定义输入TIFF文件名')

    args = parser.parse_args()

    # 检查MHA模式
    if args.inspect:
        inspect_mha(args.inspect)
        return

    # 配置
    config = ConvertConfig()

    if args.spacing:
        config.voxel_spacing_mm = args.spacing / 1000.0  # μm → mm
        print(f"自定义体素尺寸: {args.spacing} μm = {config.voxel_spacing_mm} mm")

    if args.input_dir:
        config.clean_volumes_dir = args.input_dir
    if args.output_dir:
        config.mha_output_dir = args.output_dir
    if args.tiff_name:
        config.tiff_filename = args.tiff_name

    # 创建转换器
    converter = TiffToMhaConverter(config)

    # 确定帧列表
    if args.frame:
        print(f"转换单帧: {args.frame}")
        converter.convert_single_frame(args.frame)

    elif args.all:
        # 扫描clean_volumes目录找所有帧
        frame_dirs = sorted([
            d for d in os.listdir(config.clean_volumes_dir)
            if d.startswith('frame_') and os.path.isdir(
                os.path.join(config.clean_volumes_dir, d))
        ])

        # 提取帧编号并过滤范围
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
            print(f"在 {config.clean_volumes_dir} 中未找到帧目录")
            print(f"请先运行 volume_cleaning.py")
            return

        print(f"找到 {len(frame_nums)} 帧 (范围: {frame_nums[0]} - {frame_nums[-1]})")
        converter.convert_batch(frame_nums)

    else:
        # 默认: 转换01800帧
        print("未指定帧, 默认转换 01800")
        print("使用 --frame XXXXX 指定帧, 或 --all 转换全部")
        converter.convert_single_frame('01800')


if __name__ == '__main__':
    main()
