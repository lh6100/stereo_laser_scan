# R6C 双目线扫 V2

## 亚像素特征

在「扫描存储」选择「亚像素特征」，或在历史图像回放中勾选「同时保存亚像素特征包」。在任务列表下载 NPZ。参见 [存储与字段说明](STORAGE.md) 和 [独立三角测量校验](verify_subpixel.py)。

## 诊断视频

网页的「扫描存储 → 诊断视频」默认关闭。可按需启用双目 H.265 录像和 H.264 预览。配置、资源开销和实机对照见 [扫描视频说明](VIDEO_V2.md)。

## 扫描方向

V2 网页默认使用智能双向。每次启动只执行一程，扫描结束后关光、失能，不自动启动下一程。启动时用电机实测角度选择距离较近的起点，等距时选左端。要覆盖同一物理区域，请选“按已记录安全限位扫”。使用相对当前位置模式时，区间会随当前位置移动，再由安全限位裁剪。

| POST /api/scan/start 参数 scan_direction | 行为 |
| --- | --- |
| auto | 按启动时读取的实测位置选择方向 |
| forward | 从低角度端扫到高角度端，即左至右 |
| reverse | 从高角度端扫到低角度端，即右至左 |

省略参数的旧客户端仍按正向运行。智能或反向扫描要求关闭实验性低速补偿。MIT_RT、MIT_RT_COUNT 和 POS_VEL 均按正的 speed_rad_s 指定速率。限制、急停、反馈新鲜度和温度保护保持不变。方向改变不交换相机，不镜像点云。记录按实际采集时间排列，manifest.json 内 direction_mode 为请求模式，scan_direction 为实际方向，actual_bounds_rad 始终升序，sweep_endpoints_rad 按起止顺序。反向扫描必须同时更新 libpipeline.so 和 libstereo_motor_native.so 以及 Python 端。

2026-12-15 · V2 已接管 8080，工作目录 /home/pi/stereo_laser_scan_v2。系统服务 stereo-v2-web 启动时会拉起 stereo-v2-engine，已启用 --live。原版 stereo-laser-web 已停用。已验证 MIT_RT 和固定位置码的双目实扫。
 
当前 8080 启用了 STEREO_OPEN_WEB=1，免登录且不限制客户端 IP 或主机名。所有能访问该端口的设备均可操作扫描，仅在可信网络内使用。配置文件为 ~/.config/stereo-v2/operator.env。
 
 回退前确认任务已结束且激光关闭。执行 sudo systemctl disable --now stereo-v2-web，然后 sudo systemctl stop stereo-v2-engine，最后 sudo systemctl enable --now stereo-laser-web。
 
## 相机触发

六个分辨率预设均可切换等时或角度触发。默认等时，切换分辨率和密度时保留用户选择。CPU 6 的 FIFO 30 线程按单调时钟绝对时刻发脉冲，扫描前检查左右相机尺寸和帧率。进入匀速段后启动，激光仅在扫描窗口持续点亮。等时模式的 step_deg 仅表示根据设定速度计算的名义间距。实际空间采样间距随电机速度变化。按角度采样请显式传 trigger_mode="angle"。

| 分辨率 | 等时周期 | 帧率 |
|---|---:|---:|
| 1224×768 | 17.5 ms | 57.14 fps |
| 1224×1024、1600×1024、2448×1024 原生 | 22.5 ms | 44.44 fps |
| 全视野 2×2（1224×1024） | 41.25 ms | 24.24 fps |
| 2448×2048 | 44 ms | 22.73 fps |

若上一帧 GPIO 写入返回偏晚，等时线程会等待到距上次返回至少一个周期减 200 微秒的时刻。后续帧沿用原绝对时间表。若无法在原计划后 500 微秒内开始写入，仍停止扫描。frames.csv 中 spacing_wait_us 记录为保证间距追加的计划等待，gpio_write_us 记录写入耗时。

等时线程在允许触发前 1 毫秒唤醒，在 CPU 6 上等待到期，等待期间响应停止请求。提前唤醒不改变触发时刻。若调度超时，服务日志的 wake_delay_us、spin_overrun_us 和 lock_sample_us 分别记录唤醒延迟、最后等待阶段的额外耗时以及获取锁和读取反馈样本的耗时，单位均为微秒。

日志 frames.csv 的 trigger_deadline_mono 是等时触发的计划时刻，t_trigger_mono 为 GPIO 拉高写入返回后的主机时间，单位为秒。manifest.json 的 trigger_stats 记录间隔标准差和最大绝对偏差。等时模式下 grid_missing 对应缺少的时间槽，不代表等角度覆盖。更新时同步编译 libpipeline.so 并更新 worker_v2.py。

## 当前 Git 部署

板端与开发机均跟踪 [main 分支](https://github.com/lh6100/stereo_laser_scan/tree/main)。推送不会自动更换板上运行的代码。

- 在线扫描默认使用 [MIT_RT](deploy/POS_VEL.md)，可选 MIT_RT_COUNT 和 POS_VEL，目标发送频率为 1000 Hz。电机线程使用 CPU 7 和 SCHED_FIFO 40。相机触发线程使用 CPU 6 和 SCHED_FIFO 30，独立输出 300 μs 脉冲。仓库不含 PREEMPT_RT 内核。
- 系统服务使用 deploy/stereo-v2-engine.service 和 deploy/stereo-v2-web.service。deploy/rt.conf 对应 /etc/systemd/system/stereo-v2-engine.service.d/50-rt.conf。修改服务配置后需单独更新已安装的文件并重新加载 systemd 配置。
- 标定、限位、模型、外部电机驱动与 Python 环境在板上单独维护。新克隆需要配置这些依赖。请保留 Git 忽略的设备参数和扫描数据。
- 更新前执行 `git status --short`、`git fetch origin` 和 `git diff HEAD..origin/main` 检查本地与远端差异。确认任务已结束、电机停止、激光关闭，再停止两个 V2 服务。使用 `git pull --ff-only origin main` 更新，执行 `make -B -j3` 重建。运动轨迹和单元测试通过后再启动 stereo-v2-web 并确认两项服务正常。

## 历史开发记录

以下保留早期并行验证版记录。服务、端口、功能和控制频率以本页上方的当前部署说明为准。

## 启动和使用

Windows 在本目录运行以下命令，按 SSH 的提示登录，保留窗口。脚本使用本机 known_hosts 中已核验的板端别名。然后在浏览器打开 http://127.0.0.1:8082 。若本地端口冲突，可单独改 SSH 转发的本地端口。关闭隧道不影响已启动的板端任务。

```powershell
.\Open-V2.ps1
```

管理页面打开后应显示设备模式。不要把端口转发给其他网络用户。

1. 在历史图像回放中选择 scan_20261211_060352。保持两个复选框不选，以历史摘要的阈值、深度范围及垂直补偿重算。
2. 勾选中值扣背景、垂直补偿置零，再建立独立任务。查看远处条纹、近处弱线和截面数。7 m 是诊断分界，未在算法中统一裁剪。
3. 在 V2 重建结果选择查看、下载、拟合、滤波、上采样或网格导出。原始扫描来自 /home/pi/scans，只读。删除操作只作用于 V2 结果。融合读取独立的 measured.ply，禁止使用带风险标记的输入。
4. “停止 V2 任务”只请求停止新引擎任务，不能用于停止 8080 正在执行的工作，也不能代替现场急停。

## 板端命令

```bash
cd /home/pi/stereo_laser_scan_v2
PY=/home/pi/dm-socketcan-migration/.venv/bin/python
systemctl status stereo-v2-engine stereo-v2-web
"$PY" cli.py caps
"$PY" cli.py status
"$PY" cli.py replay scan_20261211_060352 --background --zero-dy
"$PY" cli.py stop
```

停止 V2 时先等待任务退出，再运行下列命令。旧版服务不依赖这两个进程。

```bash
sudo systemctl stop stereo-v2-web stereo-v2-engine
```

## 组件与边界

- engine/server.cpp 是独立 C++17 服务。使用用户私有的 Unix SOCK_SEQPACKET 套接字和独占锁，串行接收任务，管理子进程、状态、取消和异常退出。请求为 STATUS、CAPS、STOP 或 R 后接 JSON。默认拒绝硬件任务。临时状态保存在内存中，任务退出后只发布完成的目录。
- worker_v2.py 在隔离的任务子进程内加载标定、计算校正映射、调用板上原有 Python 设备协议初始化和停机流程。每帧数据不通过 Python 消息队列。设备访问与 Web 进程分开。
- engine/pipeline.cpp 是两种输入共用的 C++ 流水线。历史模式从磁盘读 PNG，设备模式消费 gige_rx_native.cpp 句柄。校验图像尺寸、块号、包序、帧间隔。16 个双目槽、3 个工作线程负责写图及三角化，按触发编号依序发布。回放满队列等待，设备模式满队列中止。16 槽仅指图像环，标定映射、GigE 队列、临时数组和点云另计。
- motor_native.cpp 与 engine/motion.hpp 承担单程 MIT_SERVO 控制、三次平滑速度函数的解析积分、恒速段及固定角网格。400 Hz 是主机发送设定，反馈分辨率未变。网格以恒速段起点为基准，端部留加减速距离。0.025 rad/s 和 0.35 s 时每端约 0.251°，6° 总行程内恒速窗口约 5.50°。不会向已示教限位外扩展。曝光中点只做估计。
- 实时硬件路径使用已核验的外部 /home/pi/dm-j4310-socketcan 驱动设置看门狗、使能、停机和恢复寄存器。角度触发和 TTL 写入在 C++。可选试验性关光背景用三对平均。相机配置、标定和 PLY 汇总仍有 Python 逻辑。在线模式尚未实机验收。
- reconstruct_native.cpp 负责三角化，engine 下的 filters、surface、npu、registration 分别负责滤波、曲面、RKNN 和配准。原有 CPU 后端保留。在线流程不自动用扫到的亮线更改标定。
- web_v2.py 和 static/v2.html 复用旧版 WebGL 与后处理。读进度使用套接字，点云增量用文件映射，不用每帧 JSON 传原图。板端仍保留旧版模块用于兼容和测试。V2 禁止手动激光、在线标定、限位示教、预览和覆盖式重算，这些功能仍由原版管理。
- 运行所用标定、模型及示教限位是建立 V2 时单独复制的快照，原版重新标定或更新限位后不会自动同步。机型相关的约 80 MB 标定文件、NPU 模型、外部电机仓库和 Python 环境均留在原板上，未打进源码包。

## 输出与质量

sessions/scan_* 保存 manifest.json、frames.csv、reconstruct_summary.json、measured.ply 及可后处理的 pointcloud.ply。回放原始记录在 manifest.records，frames.csv 的硬件字段仅在线采集有效。临时目录 .partial_* 不作为完成任务展示，异常任务保留供诊断。标定文件按 SHA-256 在 sessions/.calibration 去重。首轮全库回归保存在独立的 results 目录，未放入可融合的 sessions。程序不自动清理历史数据或未完成任务。

原图完整性、重建是否完成、几何质量分别核验。原图包不完整时拒绝。缺原始完整性、原触发数与图像不符、历史或当前 |dy| ≥ 4 px、7 m 以外占比 >20%、非空帧不到一半、缺格、实验性扣背景等标记待复核。实际新采集也暂不自动放行融合。Web 对配准最低 fitness <0.30 或平均内点 RMSE >8 mm 的结果停止发布。这些初筛阈值需结合目标距离和工件调整，不能证明绝对精度。当前未提供人工绕过按钮。

## 构建、测试与验收

使用板端 g++、make、pkg-config、OpenCV 4 开发库和原 Python 虚拟环境。可选 RKNN 依赖 rknn_api.h、librknnrt.so 与 models。重新构建前先停止 V2，避免运行中替换动态库。

```bash
cd /home/pi/stereo_laser_scan_v2
PY=/home/pi/dm-socketcan-migration/.venv/bin/python
make -j3
./motion-test
PYTHONPATH=/home/pi/dm-j4310-socketcan OPENBLAS_NUM_THREADS=1 "$PY" -B -m unittest discover -s tests -v
systemctl --user link "$PWD/deploy/r6c-v2-engine.service" "$PWD/deploy/r6c-v2-web.service"
systemctl --user daemon-reload
systemctl status stereo-v2-engine stereo-v2-web
```

smoke_v2.py 在独占的回放服务上测试取消、错误、实时预览、质量拦截，会建立测试结果。regression_v2.py 在服务空闲时顺序回放历史库及五组背景对照，生成独立任务和 run/regression-*.csv。首轮回归记录为 run/regression.csv。

## 实机切换前

部署单元没有 --live。管理端额外要求设置 STEREO_WEB_KEY，设备模式与原服务不得并行。软件检查不能代替物理互锁。先核对最新标定、限位、急停和独立断光能力，再以假负载验证异常退出与关断，然后分开验收关光电机、相机同步、原图存储、标准件精度。实机首测应单独制定受限行程方案，勿直接按整段示教范围运行。保留原版作为回退。
