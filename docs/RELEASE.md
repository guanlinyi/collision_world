# 数据分发与第三方材料

## 2026-12-13｜单相机几何与首次接触

[新增模块](../estimate_geometry/from_video/README.md)提供从一张无损灰度图重算相机、用缓存轮廓重新摆车、用多帧标线读数求相机高度、由双车位移判断首次接触的独立例子，以及从数值结果复算的分组评测。原案例 07、11 的素材和回放程序沿用原版。

画面和仿真测量由项目使用 [CARLA 0.9.15](https://github.com/carla-simulator/carla/tree/0.9.15#licenses) 生成。场景与车辆资产归属 CARLA 团队和相应贡献者，遵循原有资产条款。参见 [Dosovitskiy 等，CARLA 论文，2017](https://proceedings.mlr.press/v78/dosovitskiy17a.html)。公开的派生材料包括灰度转换的道路图、从静态深度测量抽取的稀疏车身外形、图像线与点、运动参考表、预测框和仿真参考。未打包地图、原始网格、材质、完整行车视频或仿真引擎。

轮廓来自项目对同帧 RGB 的 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) 和 [SAM 2](https://github.com/facebookresearch/sam2) 运行结果。分割得到的轮廓可能有误差。新增模块只使用缓存观测，不附这两套模型的代码或权重。图中车辆外形用于重投影，是否实际碰到以仿真物理回调为评分依据。

## 2026-11-15｜原始发布范围

整理日期：2026-11-15。本仓库按项目所有者的明确要求整理发布，收录研究复现所需的源码、仿真样本、个人小型权重与验收摘要。没有为全部内容添加统一MIT许可；第三方代码、资产和权重保留各自来源与使用条件。

早期V-JEPA车辆关系、接触和事件学习来自公司项目阶段；发布版选取其训练核心、教师生成与独立推理，不包含公司实采视频、企业适配配置或私有服务。后续二维到三维几何路线属于个人研究，源码、已有小型权重与样本出处列在来源清单中。本文说明收录范围，不把来源记录解释成对第三方材料的新授权。

## CARLA与派生产物

[CARLA 0.9.16官方许可说明](https://github.com/carla-simulator/carla/tree/0.9.16#licenses)分别说明CARLA专有代码采用MIT、CARLA专有资产采用CC-BY，并指出Unreal Engine遵循自身条款。该页面没有明确写出资产CC-BY的版本，本整理不自行补写版本或扩大授权范围。发行时应核对实际使用的CARLA版本、资产来源与对应条款，保留所需归属说明。

本候选中的CARLA生成RGB、mask及SOURCE表面凸体保留CARLA资产来源和派生关系，不被本项目重新许可。SAM选择流程产生的部件mask不是人工语义真值，SOURCE凸体不是完整可编辑车辆资产或真实物理碰撞器。最新求解核心另带原SOURCE三角形/精确边索引作为已知几何输入，仍保留CARLA资产CC-BY归属，不是重新许可。没有携带完整CARLA地图、原GLTF/FBX材质纹理包或Unreal Engine发行包。

## 网页、字体与第三方权重

Three.js原MIT文本及作者归属保存在[LICENSE_Three.txt](../inspect_predictions/web_rich/input_txt/LICENSE_Three.txt)，仅覆盖相应Three.js代码，不能推及训练源码、图像或数据。Noto字体未搬入，网页改用系统字体。

V-JEPA、SAM的官方权重未打包，也没有重新许可。获取外部权重和上游代码时应分别记录官方来源、对应版本和hash，并保留各自条件；本候选不提供来源不明的镜像。个人SurfaceNet历史小型权重与合成输入软件验收新产生的小型checkpoint有明确不同来源，不能把后者当成训练复现后的事故检测模型。

## 数据与仓库包装

源码、数据与展示材料合计约460MB，其中160张原RGB为407,992,772字节，约408MB。最终体积与hash以统一来源清单和Git记录为准；本地浏览器缓存和实验产物不计入发布数据。

大量RGB、部分NPZ和个人权重通过Git LFS管理；源码、协议、截图和必要数值在普通Git文件中。克隆时先安装Git LFS并执行 `git lfs pull`；网页下载ZIP的LFS内容取决于GitHub仓库设置，不作为推荐获取方式。

`experiments/`中的本地验收产物、浏览器配置/缓存、调试日志和本地进展日记已排除。公开验收摘要位于 `docs/validation/`，实际界面截图位于 `docs/showcase/`。`inspect_predictions/便携完整回放_20261115.md`按所有者要求仅本地保留，不提交或导出。本轮未删除本地证据。来源清单里的旧路径只用于溯源，正式入口不依赖旧E/G/F盘数据。

当前可运行范围与仍需资源见[VALIDATION.md](VALIDATION.md)。两个短片段的几何接触结果不能升级为事故识别、真实道路可靠性或跨场景泛化声明。
