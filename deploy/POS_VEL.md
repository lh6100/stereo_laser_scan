# V2 单程实时控制

网页和在线任务默认 MIT_RT，三种模式均使用 1 kHz 单程控制、相同的反馈保护、扫描限位和独立相机触发。仅在扫描时临时设置模式和看门狗，确认失能后恢复。旧网页请刷新，密度预设保留当前控制模式。

MIT_RT 和 MIT_RT_COUNT 使用模式 1。Kp=400，Kd=1.2，匀速段位置误差积分系数为 3，前馈力矩限幅 0.35 Nm。MIT_RT 按实际经过的时间生成位置。MIT_RT_COUNT 按已发送的周期数推进轨迹，匀速段从首个位置码累加，每周期累加 speed × 0.001 × 65535 / (2 × pmax)，满 1 才前进一个 MIT 位置码。迟到不突发补发。接近起点和加减速段仍按轨迹生成位置。pmax=12.5 rad 时每码约 0.02186°，0.038 rad/s 下约每 10 或 11 个周期推进一码。该码是 MIT 绝对位置字段的单位，与转子编码器的原始计数不同。相机仍按反馈角度触发。

POS_VEL 使用模式 2，沿时间轨迹每毫秒发送绝对位置和正速度上限。到起点的速度上限为 0.05 rad/s（扫描速度更高时与其相同），扫描和终点保持使用扫描速度上限。电机内部增益保持原值。

每个实扫目录的 motor_cycles.csv 使用 CLOCK_MONOTONIC。deadline_ns、wake_ns 是计划和实际唤醒时间，send_start_ns、send_end_ns 围住 SocketCAN send 调用，不能用于测量总线真实发帧时刻。feedback_ns 是主机读取反馈的循环时间。反馈序号重复表示沿用了上一条状态。target_rad 记录发送的位置（MIT 按发出的码值反算，POS_VEL 为实际浮点值），mit_position_code 是 MIT 位置码，POS_VEL 时为空。reference_rad_s 为轨迹速度，limit_rad_s 为模式 2 速度上限，MIT 时为 0。actual_rad、velocity_rad_s、torque_nm 是最新反馈。skipped 是该行后跳过的周期数。周期缓存预分配，停机后写盘，进程遭强制终止时缓存可能丢失。

## R6C 部署

在原有服务与外部驱动基础上，先停机、关光、停止 Web 与引擎。编译并运行单测，确保 motor_native.py 和 libstereo_motor_native.so 同步更新。使用系统级服务和以下文件。变更前备份已有配置。

- deploy/rt.conf 安装到 stereo-v2-engine.service.d/50-rt.conf，引擎进入顶层 stereort.slice，普通线程使用 CPU 0–6，电机线程单独绑定 CPU 7。
- deploy/housekeeping.conf 安装到 system.slice.d 和 user.slice.d，deploy/init-cpus.conf 安装到 init.scope.d，均以 70-stereo.conf 命名。普通服务、会话和 init 可用 CPU 0–6。
- 将 deploy/governor.py 和可执行 deploy/shield.sh 安装到 /usr/local/lib/stereo-v2，由 root 管理。安装 deploy/stereo-v2-performance.socket、对应的 @.service 和 stereo-v2-shield.service，重新加载 systemd 并启用 socket 和 shield 服务。调频服务仅持有扫描套接字期间切换共享策略 CPU 6、7，断开即恢复。shield 保存并修改默认 IRQ 与非绑定工作队列掩码，停止时恢复。
- 检查所属 CPU、频率恢复及失能，然后再启动 Web。系统级限制适用于本机 8 核拓扑，无法排除本地定时器及所有内核线程。内核启动隔离需要单独验证，不随应用发布。

回退先停止扫描并确认失能和关光，停止 Web 与引擎，再停止 shield 和调频 socket，撤销对应的 CPU 限制和引擎 drop-in，恢复服务与应用备份并重新加载 systemd。不要在运行目录清理未跟踪的标定、限位或采集文件。
