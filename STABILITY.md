# NanoPi V2 稳定性验证与故障恢复

## 采集与诊断

电机线程在 CPU 7 以 FIFO 40 运行。等时脉冲线程在 CPU 6 以 FIFO 30 运行。工作进程启动时把普通工作线程从 CPU 6 和 7 移开。电机每次发布完整反馈后才更新环形缓冲区的可读位置。触发仍检查反馈时间、最小间隔、触发截止时间和停止状态。未放宽 12 ms 反馈时限和 500 μs 调度上限。

deploy/stereo-left-irq 对应板端 /usr/local/sbin/stereo-left-irq。仅匹配指定 MAC、序列号和 USB 模式的绿联设备。路由器 USB 中断改用 CPU 3。保留原有 udev 插拔绑定和拔出时恢复旧掩码的逻辑。无需改 IP、相机网口或内核引导配置。

在网页“扫描存储”中点“存储管理”，单选任务后点“任务诊断”。导出 JSON 可查看阶段、输入参数、相机接口、收帧与丢帧统计、末帧包数、逐周期日志尾部、异常及堆栈。相机完整帧数含暗场。相机未连接或旧任务没有的字段留空。ZIP 含任务内可用的原始日志。诊断文件包括 diagnostics.json、camera_stats.csv 和 native.log。任务进程写阶段检查点，正常异常会写最终报告。突然断电、硬崩溃或磁盘写满时只能依靠最后成功写入的检查点、文件和系统日志，不能保证完整堆栈。

极线估计至少需要 4 个有效样本，排除弱峰、重复强峰和搜索边界。仅可信结果可标为已验证，保留原始估计及核验原因。在线缓存按标定哈希和相机预设分隔，只有通过质量检查的非空在线任务能更新缓存。回放不改在线缓存。

## 恢复

单选带连续逐帧记录和临时点云流的中断任务，点“恢复点云”。操作仅在空闲时运行。原始 .partial_scan_ 目录保持不变，用同编号创建独立 scan_ 部分结果，禁止覆盖已有结果。使用可核对的连续帧记录和完整 XYZ-I 数据，记录前缀校验和与舍弃字节数。未提交的原图不计入配对数。补偿重算中断、非有限坐标、符号链接或空间不足时拒绝发布。部分结果禁止融合。请先导出确认再考虑清理源文件。

## 无实物压力测试

在板端 V2 工作目录执行下列命令。模拟使用本地 UDP、CAN 套接字对和内存文件，独立使用系统实时调度。请在设备空闲时运行。每次使用新的日志文件名。

```sh
sudo systemd-run --wait --pipe --collect --uid=pi --slice=stereort.slice \
  --property=LimitRTPRIO=40 --property=WorkingDirectory="$PWD" \
  /usr/bin/env OPENBLAS_NUM_THREADS=1 PYTHONPATH=/home/pi/dm-j4310-socketcan \
  STEREO_TRIGGER_CPU=6 STEREO_TRIGGER_FIFO=30 STEREO_MOTOR_CPU=7 STEREO_MOTOR_FIFO=40 \
  /home/pi/dm-socketcan-migration/.venv/bin/python -B stress_v2.py \
  --count 12 --output "$PWD/run/sim-$(date +%s).jsonl"
```

模拟循环依次覆盖 17.50、22.50、41.25、44.00 ms 触发周期。每轮记录结果及触发统计。每轮均校验帧、GPIO、停止命令、CAN 位置指令和左右接收计数。硬件模式须显式指定 --live、--attended 和经现场确认的两端 --limits-rad。仅在有人看护、急停可用、光路受控且批准实际次数后使用。每次实扫独立检查限位、温度、电压、磁盘余量、关光及失能，异常停止后不自动重试。报告中的采集完整与点云质量复核是两个独立指标。
