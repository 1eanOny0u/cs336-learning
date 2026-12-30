# CS336 第 8 天：优化器与训练步

建议用时：约 25 分钟阅读，留 5 分钟做文末自测。

材料来源：Stanford CS336 Spring 2026 官方讲义 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) 中的 `optimizer()` 和 `train_loop()`（以及这两段里用到的 `AdaGrad`）。昨天把前向和反向的 FLOPs 加起来，得到了那个 6。今天按讲义 `main()` 的调用顺序，先看优化器如何保存状态、更新参数，再给一步训练记下显存和计算量，最后把这些步骤收成一个训练循环。课程总入口：[cs336.stanford.edu](https://cs336.stanford.edu/)。

今天这一段讲义没有单独配图。介绍 AdaGrad 时会链到原文；讲到 Transformer 的记账时，会链到讲义推荐的两篇博文。

---

## 先把今天放回主线

昨天停在：一步训练（前向加反向）大约是 \(6 \times\)（数据点数）\(\times\)（参数量）个 FLOPs。今天还是给训练做 resource accounting，只是镜头从“梯度怎么回传、FLOPs 怎么数”，转到“参数怎么更新，这一步还要占哪些显存”。

讲义希望你带走的，还是那三类：

- **Mechanics**：AdaGrad 如何保存平方梯度并更新参数；`step()` 和 `zero_grad()` 各做了什么；一次训练步里要记哪几块显存；训练循环的固定步骤。
- **Mindset**：训练步的资源不能只记参数，还要记梯度、激活和优化器状态。
- **Intuitions**：优化器状态习惯用 fp32；AdaGrad 每参数 4 字节（二阶矩），Adam 每参数 8 字节（一阶矩和二阶矩）；一步训练的计算量就是 \(6 \times B \times\)（参数量）。

## 1. 先把优化器家族排个队

讲义先让你回想昨天那个深度网络，再用一组更小的数字把流程走通：批次大小 \(B = 2\)，宽度 \(D = 4\)，层数 \(L = 3\)。

在动手之前，它先用几句话把常见优化器排成一条线：

- momentum = SGD + 对梯度做指数平均
- AdaGrad = SGD + 按 \(\mathrm{grad}^2\) 做平均
- RMSProp = AdaGrad，但对 \(\mathrm{grad}^2\) 改用指数平均
- Adam = RMSProp + momentum

今天具体实现的是 [AdaGrad（Duchi, Hazan, Singer, 2011）](https://www.jmlr.org/papers/volume12/duchi11a/duchi11a.pdf)。核心代码是：

```python
class AdaGrad(torch.optim.Optimizer):
    def __init__(self, params: Iterable[nn.Parameter], lr: float = 0.01):
        super(AdaGrad, self).__init__(params, dict(lr=lr))

    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                # Optimizer state
                state = self.state[p]
                grad = p.grad.data

                # Get squared gradients g2 = sum_{i<t} g_i^2
                g2 = state.get("g2", torch.zeros_like(grad))

                # Update optimizer state
                g2 += torch.square(grad)
                state["g2"] = g2

                # Update parameters
                p.data -= lr * grad / torch.sqrt(g2 + 1e-5)
```

讲义把 AdaGrad 概括成“在 SGD 上按 \(\mathrm{grad}^2\) 做平均”。对照这份实现，可以看得更具体：每个参数都有一份优化器状态 `g2`，代码注释把它写成到当前步为止的平方梯度之和 \(\sum_{i<t} g_i^2\)；每走一步就累加 `grad^2`，再用 \(\mathrm{lr} \cdot \mathrm{grad} / \sqrt{g_2 + 10^{-5}}\) 去更新参数。分母里那个很小的 \(10^{-5}\) 是为了避免 \(g_2\) 接近 0 时除零。历史梯度大的坐标，分母更大，这一步的更新就会更小。

有了优化器，一次更新就是四步：

```python
optimizer = AdaGrad(model.parameters(), lr=0.01)

# Compute gradients
x = torch.randn(B, D, device=cuda_if_available())
y = torch.tensor([4., 5.], device=cuda_if_available())
pred_y = model(x).mean()
loss = F.mse_loss(input=pred_y, target=y)
loss.backward()

# Take a step
optimizer.step()

# Free up the memory
optimizer.zero_grad(set_to_none=True)
```

前向算出损失，`backward()` 写出梯度，`optimizer.step()` 用梯度和优化器状态更新参数，最后 `zero_grad(set_to_none=True)` 把梯度清掉。讲义特别写了一句：这样是为了把这块显存释放掉。`set_to_none=True` 不是把梯度张量填成 0 继续占着，而是丢掉引用，让这块内存可以收回。

## 2. 给训练步记显存

还是这个小网络，参数量仍是 \(D \times D \times L\)。讲义把一步训练用到的显存拆成四块，并注明各自的数据类型：

```python
num_parameters = D * D * L
parameter_memory = 2 * num_parameters          # (2 bytes for bf16)
gradient_memory = 2 * num_parameters           # (2 bytes for bf16)
optimizer_state_memory = 4 * num_parameters    # (4 bytes for fp32)
activation_memory = 2 * (B * D * L)            # (2 bytes for bf16)
```

也就是说：参数和梯度用 bf16，每参数各 2 字节；激活也是 bf16，形状按 \(B \times D \times L\) 来记，再乘 2 字节；优化器状态则用 fp32，每参数 4 字节。讲义解释了为什么优化器状态常留在 fp32：为了稳定，因为它要在很多步上累加（平方）梯度的平均。

优化器状态具体占多少，取决于你用哪一种优化器：

- AdaGrad：每参数 4 字节，用来存二阶矩；
- Adam：每参数 8 字节，用来存一阶矩和二阶矩。

今天例子里的 `optimizer_state_memory = 4 * num_parameters`，对应的就是 AdaGrad 这一份 fp32 的二阶矩。若换成 Adam，优化器状态会变成每参数 8 字节。把参数 2 字节、梯度 2 字节和这两份状态 8 字节加起来，就是第 4 天用过的「大约 12 字节/参数」：第 4 天是按 AdamW 说的，同样是两份 fp32 状态。第 4 天也提醒过，用这个数去估“最大能训多大模型”时，激活还没算进去，所以只是上限。

今天则把四块加在一起：

```python
total_memory = parameter_memory + activation_memory + gradient_memory + optimizer_state_memory
```

把讲义里这组小数字代进去（讲义用 `@inspect` 查看这些量，下面的具体字节数是按公式算出来的，原文没有直接写出）：\(B = 2\)，\(D = 4\)，\(L = 3\)，于是参数量是 \(4 \times 4 \times 3 = 48\)；参数和梯度各 \(96\) 字节，AdaGrad 的优化器状态是 \(192\) 字节，激活是 \(48\) 字节，合计 \(432\) 字节。数字本身很小，因为这只是为了看清公式而选的玩具尺寸；要记住的是这四块分别是什么、用哪种精度。

## 3. 一步训练要算多少

显存记完，计算量只有一行，而且就是昨天那个 6：

```python
num_parameters = D * D * L
flops = 6 * B * num_parameters
```

这里的 \(B\) 是这一步里的数据点数（批次大小）。对 \(B = 2\)、参数量 \(48\)，按公式算出来是 \(6 \times 2 \times 48 = 576\) 个 FLOPs。同样，讲义没有直接写出 \(576\)，它是代入公式得到的。

请注意不要和网络宽度的 \(D\) 混在一起。昨天已经说过：在总公式 \(C = 6ND\) 里，\(N\) 是参数量，\(D\) 是 token 数，也就是这里的“数据点数”。今天这一段里，宽度仍叫 \(D\)，数据点数则写成了 \(B\)。

## 4. Transformer 也是同一套想法

讲义补了一句：给 Transformer 做同样的记账会更复杂，但思路相同。Assignment 1 会要求你去做这件事；我们这个月先不做作业，今天只要留下“参数、梯度、激活、优化器状态，再加上那个 6”这套框。

若想看 Transformer 上更细的展开，讲义推荐了两篇博文：

- 讲训练显存的：[Transformer Memory Arithmetic: Understanding all the Bytes in nanoGPT](https://web.archive.org/web/20251011221025/https://erees.dev/transformer-memory/)（讲义里的原链接是 `https://erees.dev/transformer-memory/`，目前打开是 404，上面是可访问的网页存档）
- 讲 FLOPs 的：[Transformer FLOPs](https://www.adamcasson.com/posts/transformer-flops)

## 5. 把这些步骤收成一个训练循环

前面只走了一步。`train_loop()` 把同样的步骤重复几轮，看成一个完整的小循环。

设定还是玩具规模：有一个“真正的”线性函数，权重是 \((0, 1, 2, \ldots, D-1)\)，其中 \(D = 16\)。数据加载器每次给出一个批次：

```python
B = 4  # Batch size
def get_batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(B, D).to(cuda_if_available())
    true_y = x @ true_w
    return (x, true_y)
```

模型仍是昨天的 `DeepNetwork`，这次是 \(L = 2\) 层；优化器还是刚才的 AdaGrad。然后训练 3 步：

```python
num_train_steps = 3
for t in range(num_train_steps):
    # Get data
    x, y = get_batch()

    # Forward (compute loss)
    pred_y = model(x).mean()
    loss = F.mse_loss(pred_y, y)

    # Backward (compute gradients)
    loss.backward()

    # Update parameters
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
```

每一步都是同一件事：取数据，前向算损失，反向算梯度，再用优化器更新参数并释放梯度。今天要带走的，不是这 3 步会不会拟合好那个线性函数，而是训练循环的骨架已经齐了。

---

## 今天可以先停在这里

如果抓住了下面几条，今天就够了：

- 常见优化器可以排成一条线：momentum、AdaGrad、RMSProp、Adam。今天实现的 AdaGrad 为每个参数保存一份 `g2`（平方梯度的累积），并用 \(\mathrm{lr} \cdot \mathrm{grad} / \sqrt{g_2 + 10^{-5}}\) 更新参数。
- 一次更新是：前向、反向、`step()`、`zero_grad(set_to_none=True)`。最后一步是为了把梯度占用的显存释放掉。
- 一步训练的显存要记四块：参数、梯度、优化器状态、激活。前三者里，参数和梯度常用 bf16（各 2 字节/参数），优化器状态常用 fp32；AdaGrad 是 4 字节/参数，Adam 是 8 字节/参数。今天的合计把激活也加进来了。
- 一步训练的计算量是 \(6 \times B \times\)（参数量），也就是昨天那个 6。Transformer 的记账更复杂，但想法相同。

## 5 分钟自测

先不要往回翻，用自己的话写一写：

1. 讲义是怎样从 SGD 一路排到 Adam 的？在今天的 `AdaGrad` 里，`g2` 存的是什么？参数是按哪条公式更新的？为什么 `step()` 之后还要 `zero_grad(set_to_none=True)`？
2. 一步训练的显存被拆成哪四块？按讲义的混合精度，哪些用 bf16，哪些用 fp32？为什么 AdaGrad 是每参数 4 字节，Adam 却是 8 字节？这和第 4 天“大约 12 字节/参数”的上限（激活另计）如何对上？
3. 为什么一步训练的 FLOPs 可以写成 \(6 \times B \times\)（参数量）？这里的 \(B\) 和公式 \(C = 6ND\) 里的 \(D\)，分别指什么？把 `train_loop()` 里的每一步用自己的话按顺序列出来。

写完发给我，我们对照讲义对一下。讲义的下一段仍在同一份 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py)，从 `gradient_accumulation()` 开始。`main()` 把这一段和后面的 `activation_checkpointing()` 放在“更多显存优化”里：激活显存会随批次变大，可以用梯度累积和激活重计算来换更大的 batch。
