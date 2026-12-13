# 相机没有给标定，能从画面里摆出两辆三维车吗？

[回到项目](../../README.md) · [English](README.en.md)

先看同一帧。后车是一辆厢式货车，前车是一辆轿车。图里能看见两辆车的外缘，可是要判断有没有撞上，得知道它们在三维空间里各占了什么位置。

![同一对二维轮廓，比较长方体和实测车身外形在三维拟合后的投影](pose/comparison.svg)

虚线是分割得到的二维轮廓，彩线是三维模型摆好后投回画面的外缘。相机和轮廓都不变，只把长方体换成这两种车的实测外形。**这一帧两车相对位置的误差从 54.00 厘米降到 3.47 厘米。** 这个数字要用仿真里两车的真实位置才能算出来。它回答的是车摆得准不准，碰撞还得看接下来的运动。

## 先选你想验证的部分

在仓库根目录用 Python 3.10 或更新版本运行。先试不需要任何第三方库的[录像评分](benchmark/README.md)。

```sh
python -S -B estimate_geometry/from_video/benchmark/score.py
python -S -B estimate_geometry/from_video/benchmark/score.py --case G --frame 55
```

要自己从图像或数值观测求解，装好 NumPy 和 OpenCV 后运行下面四个例子。均可用 CPU，无需启动仿真或下载模型。

```sh
python -m pip install -r estimate_geometry/from_video/requirements.txt
python -m estimate_geometry.from_video.camera.demo --check
python -m estimate_geometry.from_video.pose.demo --check
python -m estimate_geometry.from_video.camera.sequence_demo --clip W --check
python -m estimate_geometry.from_video.contact.demo
python -m estimate_geometry.from_video.contact.review
```

| 从哪个问题入手 | 程序拿到了什么 | 这次实际重算什么 |
| --- | --- | --- |
| [没给焦距，画面里一米有多长？](camera/README.md) | 一张 4K 灰度图、相邻标线中心距 3.50 米 | 找虚线和竖杆，估计焦距、路面朝向和相机高度 |
| [同一张图，两车摆在哪里？](pose/README.md) | 上图、缓存的两车分割轮廓、已知车型几何 | 重新解相机，再从两种车身外形分别拟合双车位置和方向 |
| [只有两排虚线，换条路还行吗？](camera/README.md) | 六段录像中提取的线、杆轴和相机相对旋转 | 用两侧实线补足约束，分段解焦距，逐次量相机离地多高 |
| [前车加速，后车碰到它了吗？](contact/README.md) | 八组相对运动观测、仿真动作参考表 | 比较没撞、早一步撞和晚一步撞的解释，证据不足会保留不确定 |
| [整段录像怎么才算过？](benchmark/README.md) | 保存的两车三维框、几种判法的答案、仿真记录 | 按车辆、帧、录像和驾驶分别算误差与通过数 |

## 整段录像的进展

在原有的 14 段录像、12 次驾驶上，反复用标线量相机高度后，14 段都通过了三维和首次接触的联合检查。换两个路段，只通过 2/4。追查发现另两段的虚线少了一排，程序没能估出相机。把实线也用上后，原来失败的两段都过了。接下来沿路换位置、再换路段另录四段，**新录的四段也都过了**。其中两次没有撞，两次都在第 39 步首次接触。

这个结果还有明确的边界。四段更难分辨的轻碰和擦过录像，一旦使用更保守的判法，四段都拿不准。每段 100 帧，只检查其中 21 个时刻的双车几何，要求覆盖第一次接触，或未撞时两车车心最近的一步。[分组结果和误差定义](benchmark/README.md)保留了没答出来和没做对的情况。

**只换拍摄地点，修复还能用吗？** 在 AH 里，仿真记下第 40 步两车轻碰。算法已经算出了判断所需的车位，却因为多要了一帧而没继续。按计算真正需要的时刻检查后，能答对第 40 步。再把车和相机一起沿同一条路前移 2 米，重新开两次。看答案前先保存两套预测，原方法联合通过 1/2，修复后通过 2/2。只在真碰的 AJ 中触发了这次修复，另一次没碰。用上面的 `contact.review` [复核两次对照](contact/README.md)。

## 仍然给了哪些条件

- 录像来自 CARLA 0.9.15。镜头可移动，未给真值焦距或相机姿态。假设主点在画面中心、方形像素、平直路面。米制尺度来自标线间距或已知前车轴距。
- 两车分别是已知的 Sprinter 和 Model 3。已知车身外形、尺寸和部分运动规律。单帧示例直接给出由 YOLO 和 SAM 2 从画面提取的可见轮廓。仿真位置和接触标签仅供评分。
- 直线同向接近，20 Hz。判定可以看后面的帧。陌生车型、弯道、遮挡、任意真实视频和实时判断都还需要另行验证。
- 各示例可以独立运行。这里没有提供从任意视频文件开始、自动分割跟踪并重算整段三维的完整程序。原[案例 07 和 11 的标定回放](../../README.md)另有入口。

运行所有示例的测试用 `python -m unittest discover -s estimate_geometry/from_video -t estimate_geometry`。图像与数值材料来源见[发布说明](../../docs/RELEASE.md)。
