# RL Stick Walker Demo

这是一个自包含的 RL 演示项目：启动后会弹出一个 Pygame 窗口，实时播放一个火柴人学习向前行走的训练过程。训练默认使用 PPO，并且会自动从最近一次 checkpoint 继续训练。当前版本的环境基于 Pymunk 2D 刚体物理，角色由躯干、双段腿、双段手臂和脚掌组成，而不是手写状态机。

## 特性

- 启动即训练，同时窗口持续播放训练中的每一步。
- 默认无限训练，直到你手动关闭窗口。
- 默认从 `checkpoints/latest.pt` 恢复；如果没有就从头开始。
- 删除 `checkpoints/latest.pt` 后，下次启动会从头训练。
- 骨架是多刚体结构：躯干、大腿、小腿、大臂、小臂、脚掌都在物理引擎里参与模拟。
- 奖励采用两阶段目标：先站稳，再开始鼓励向前走。
- 每训练一段固定步数就刷新最新 checkpoint。
- 每隔更大间隔额外保留一个归档 checkpoint，方便回退观察。

## 运行

先激活当前工作区虚拟环境，然后执行：

```bash
python main.py
```

如果你想限制训练总步数，或者改 checkpoint 频率：

```bash
python main.py --total-steps 500000 --checkpoint-interval 2048 --render-fps 60
```

## 打包成 macOS App

项目里已经带了 PyInstaller 的打包配置，可以直接生成一个双击运行的 `.app`。

先安装打包依赖：

```bash
pip install -r requirements-build.txt
```

然后执行：

```bash
./scripts/build_macos_app.sh
```

构建完成后，应用会出现在：

```bash
dist/RL Stick Walker.app
```

如果你的机器上没有可用的 macOS 代码签名证书，这个 `.app` 会是 ad-hoc 临时签名。这样通常还能本机测试，但 Gatekeeper 可能会把它标成 rejected，Finder 里也可能出现禁止符号。

如果你本机有可用签名证书，可以这样重打包并正式本机签名：

```bash
MACOS_SIGN_IDENTITY="Apple Development: Your Name (...)" ./scripts/build_macos_app.sh
```

可用证书可以先用下面这条命令查看：

```bash
security find-identity -v -p codesigning
```

这个 `.app` 是标准 macOS 前台应用。打包后的 checkpoint 不再写到应用包目录，而是写到：

```bash
~/Library/Application Support/RL Stick Walker Demo/checkpoints/
```

这样你把 `.app` 挪到别的目录或者双击启动时，续训和 checkpoint 也不会丢。

现在已经在应用激活后的顶部菜单里加了：

```text
RL Stick Walker > Open Checkpoint Folder
```

也可以直接按 `Command+O` 打开 checkpoint 目录。

如果你想改 `.app` 的 logo，把一个 macOS `.icns` 文件放到：

```bash
assets/app_icon.icns
```

然后重新执行：

```bash
./scripts/build_macos_app.sh
```

新的 `.app` 图标就会带上这个文件；如果这个文件不存在，就继续使用 PyInstaller 的默认图标。

仓库里也带了一个图标生成脚本，会按当前夜景城市风格生成：

```bash
./.venv/bin/python scripts/generate_app_icon.py
```

运行后会生成：

```bash
assets/app_icon.icns
assets/app_icon_preview.png
```

## Checkpoint 行为

- 最新 checkpoint: `checkpoints/latest.pt`
- 周期归档: `checkpoints/step_XXXXXXX.pt`

程序每次启动时都会优先读取最新 checkpoint，然后接着训练。删除最新 checkpoint 后，再启动就会从头开始。

如果你是从旧版本升级过来的：由于观测维度和动作维度已经变了，第一次启动时旧 checkpoint 会被判定为不兼容并从头开始训练；新版 checkpoint 保存后，之后就会继续按新版结构续训。

当前失败条件：如果头部高度掉到初始站立高度的一半以下，或者 30 秒内横向位移没有超过 2 米，就会判定这一局失败并重置。默认单局长度也已经拉长到 2400 步，以便这条 30 秒规则能够实际生效。