# NanoPi R6C · V2 运行保护

适用设备为这台 TF 卡启动的 RK3588S，内核 6.1.141-rt52。V2 首页点击“系统健康”可查看状态。只读接口为 `GET /api/v2/health`，响应中 `ok` 表示样本是否新鲜，`issues` 列出当前告警。网页自身存活探针为 `GET /api/v2/ping`。

## 保护范围

- PID 1 独占 /dev/watchdog0。systemd 请求 30 秒，板端报告 44 秒。PID 1 长时间不能喂狗时硬件会复位。单个 CPU 卡住而 PID 1 仍能运行时，硬件不一定会复位。缺电期间设备无法自行恢复。
- 监测服务每 5 秒检查网页、引擎、内存、最高温度、磁盘、网口、文件系统、看门狗、内核告警和激光 TTL。电压线程约每 100 ms 读取一次 simple-vin，最近一分钟的值留在内存。两次相邻读数差达到上次的 10% 且至少 0.5 V 时记录事件，同类突变每分钟最多落盘一次。亚毫秒跌落和突然断电前的最后时刻可能无法保留。判断适配器或线缆问题仍需外部记录仪。
- 阈值采用可用内存低于 512 MiB、可用存储低于 2 GiB、最高温度达到 80 °C、输入电压超出板载声明的 4.5–21 V 等条件。告警本身不触发整机重启。
- 网页和引擎异常退出后由 systemd 重启，间隔 4 秒，每 300 秒限 5 次启动。监测在开机 90 秒后处理持续无响应，连续 6 次探测失败后复查，再尝试重启仍处于 active 的故障服务，重启请求至少间隔 90 秒，15 分钟最多 3 次。网页卡住时要求引擎空闲且激光 GPIO 为低。引擎本身失联时尝试终止引擎和相关服务，退出后回落 GPIO，并尝试向专用 can0 的达妙 1 号电机发送失能指令。监测服务另有 45 秒软件看门狗。
- 引擎返回 busy、相机错误、单次扫描失败不会主动重启服务，不自动续扫或重新使能。引擎存活但子任务卡死且仍返回 busy 时，这个监测不会强制中断。人工停用的服务也不会被探针强制拉起。
- GPIO 低电平及 CAN 指令仅为软件措施。若 CPU 硬锁、CAN 断线、无应答或复位时 GPIO 悬空，软件无法保证停机。激光使能应具备硬件默认关闭和独立联锁，电机需要独立急停和经过验证的通信超时保护。不要在带动力、出光时故意停止喂狗。

## 排障记录

```sh
systemctl show -p RuntimeWatchdogUSec
systemctl status stereo-guard stereo-v2-engine stereo-v2-web
cat /run/stereo-guard/health.json
sudo cat /var/lib/stereo-guard/previous.json
sudo tail -20 /var/lib/stereo-guard/events.jsonl
sudo journalctl --list-boots
sudo journalctl -k -b -1
sudo journalctl -u stereo-guard -b
sudo ls -l /var/lib/systemd/pstore
```

每 60 秒及状态变化时落盘 current.json。新启动时保存前次快照到 previous.json。判据 unknown 为首次记录，shutdown_requested 表示已进入系统关机流程，watchdog_test 为受控测试标记，unclosed 表示上次未见正常结束标记。后者也可能是手动断电或内核挂死。看门狗测试标记来自主动试验记录，实际复位另由启动 ID、硬件寄存器和远程连接验证。事件文件保留当前和上一卷，每卷约 1 MiB。journal 设置 96 MiB、最长 7 天、为文件系统预留 1 GiB，容量不足时会提前轮换。校时前以 boot 和 up 为主。

## 部署映射和回退

本目录与运行实例的对应关系如下。系统文件为 root 所有，监测程序用系统 Python 的隔离模式运行，不从应用目录加载代码。部署前的两个网页文件在板上 /var/backups/stereo-guard-20261218-NY34P7Mm/ 。

| 仓库文件 | 生产位置 |
| --- | --- |
| guard.py | /usr/local/libexec/stereo-guard.py |
| stereo-guard.service 和 stereo-boot-marker.service | /etc/systemd/system/，均启用 |
| manager.conf | /etc/systemd/system.conf.d/80-stereo-watchdog.conf |
| journal.conf | /etc/systemd/journald.conf.d/80-stereo.conf |
| engine.conf 和 web.conf | /etc/systemd/system/stereo-v2-{engine,web}.service.d/80-guard.conf |
| net.conf | /etc/systemd/system/setup-eth-smp.service.d/80-camera.conf |

默认启动目标改为 multi-user.target。要恢复桌面可在空闲时运行 `sudo systemctl set-default graphical.target` 及 `sudo systemctl start lightdm`。这会让 Xorg 再次使用 Mali。

eth1 对应左目，规则仅在驱动为 r8125 且 MAC 匹配时，于厂商 setup-eth-smp 完成后把 rx-0 的 rps_cpus 改为 00，不调整网口地址、IRQ 或 CPU 6、7。若需回退，先停扫，将 net.conf 对应的覆盖文件移出配置目录，执行 `sudo systemctl daemon-reload` 后以 root 恢复 /sys/class/net/eth1/queues/rx-0/rps_cpus 为 0b。

完整回退需在维护窗口、激光和电机动力断开的条件下进行。先停用监测和关机标记单元，再将上表新增配置和单元移出加载目录，恢复两个原网页文件及桌面目标，保留保护脚本直到引擎退出。按计划正常重启后检查 RuntimeWatchdogUSec、启动目标和服务状态。不要直接向正在被 PID 1 管理的看门狗写入内容。未改动 TF 卡内核或 eMMC。
