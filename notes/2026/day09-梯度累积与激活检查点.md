# CS336 第 9 天：梯度累积与激活检查点

建议用时：约 25 分钟阅读，留 5 分钟做文末自测。

材料来源：Stanford CS336 Spring 2026 官方讲义 [`lecture_02.py`](https://github.com/stanford-cs336/lectures/blob/main/lecture_02.py) 中的 `gradient_accumulation()` 和 `activation_checkpointing()`（以及这段里用到的 `DeepNetworkCheckpointed`），再加上 `main()` 末尾的第 2 讲小结（Summary）。昨天把一步训练的显存拆成了参数、梯度、优化器状态和激活，计算量写成 \(6 \times B \times\)（参数量）。今天按讲义 `main()` 的调用顺序，进入“更多显存优化”（More memory optimizations）：先看梯度累积，再看激活检查点，最后用讲义自己的小结收束第 2 讲。课程总入口：[cs336.stanford.edu](https://cs336.stanford.edu/)。

今天会再用到第 7 天那张深度网络示意图。这一段讲义没有引用新的论文。

---

## 先把今天放回主线

昨天停在训练循环：取数据，前向算损失，反向算梯度，`optimizer.step()` 更新参数，再用 `zero_grad(set_to_none=True)` 释放梯度。当时显存被拆成四块，其中只有**激活**这一块随批次大小 \(B\) 变大。今天就从这里接着问：如果想用更大的批次，激活放不下怎么办？

讲义希望你带走的，还是那三类：

- **Mechanics**：梯度累积怎样把一个大批次拆成 micro batch，分几次算梯度再累加；激活检查点（activation checkpointing）怎样只保存一部分激活，在反向时把缺的重算出来。
- **Mindset**：显存不够时，可以重新安排“什么时候算、存什么”，不必放弃想要的大批次。
- **Intuitions**：激活显存和批次大小成正比；检查点放得越稀，省下的显存越多，重算的计算越多。每隔 \(\sqrt{L}\) 层存一次，是讲义给出的折中。

先提醒一件事：激活检查点还有一个别名 gradient checkpointing，和梯度累积的名字有点像，但两者做法完全不同。**梯度累积**动的是批次：分小块算梯度、累加起来，攒够一个大批次再更新参数。**激活检查点**动的是激活：前向不保存全部激活，反向时重算。下面分开看。

## 1. 大批次的好处，和它带来的显存问题

讲义开门见山，两句话：

- 大批次大小：提高训练稳定性（Large batch sizes: improve training stability）
- 但是，激活显存随批次大小增长，所以可能会不够用（However, activation memory scales with batch size, so might run out.）

它沿用了昨天的激活显存公式，只是换成了一组更大的数字：批次大小 \(B = 64\)，宽度 \(D = 1024\)，层数 \(L = 16\)。

```python
activation_memory = 2 * B * D * L  # (2 bytes for bf16)
```

每一层的激活形状是 \(B \times D\)，共 \(L\) 层，bf16 每个数 2 字节，所以激活显存是 \(2 \times B \times D \times L\)。把数字代进去（讲义用 `@inspect` 查看这个量，下面的具体字节数是按公式算出来的，原文没有直接写出）：

$$
2 \times 64 \times 1024 \times 16 = 2{,}097{,}152 \text{ 字节} = 2 \text{ MiB}
$$

这仍是玩具尺寸，要看的是比例：\(B\) 翻倍，这一块就翻倍。参数、梯度和优化器状态只跟参数量有关，不随 \(B\) 变。所以想加大批次时，最先顶上来的往往是激活。

## 2. 梯度累积：小块算梯度，攒够再更新

讲义给出的做法只有三条：

- 在 micro batch（微批次）上计算梯度
- 把梯度累加起来（不要清零）
- 每经过 \(\text{batch\_size} / \text{micro\_batch\_size}\) 步，更新参数并清零梯度

代码里的例子是把大批次切成 4 份：

```python
micro_batch_size = B / 4
activation_memory = 2 * micro_batch_size * D * L  # (2 bytes for bf16)
```

\(B = 64\) 时，\(\text{micro\_batch\_size} = 16\)。于是同一时刻只需要为一个 micro batch 保存激活（同样是按公式算出的）：

$$
2 \times 16 \times 1024 \times 16 = 524{,}288 \text{ 字节} = 0.5 \text{ MiB}
$$

正好是原来 2 MiB 的四分之一。

过程可以这样理解：依次拿 4 个 micro batch，每个都做前向和反向，把得到的梯度加到同一份梯度上，中间不调用 `zero_grad`。做完 4 个之后，\(64 / 16 = 4\) 步已经走完，这时才 `optimizer.step()` 更新参数，然后清零梯度，开始下一个大批次。参数更新看到的，是这 4 个 micro batch 合起来的梯度，相当于用了批次大小 64；而显存里同时存在的激活，只对应批次大小 16。

这里的“不清零”和“清零”，针对的都是参数上的梯度 `p.grad`，也就是昨天 `zero_grad` 释放的那一块；它和优化器状态（比如 AdaGrad 的 `g2`）无关。

代价方面，讲义这一段没有写计算量。可以自己想一想：4 个 micro batch 加起来仍是 64 个数据点，前向和反向都要做，所以总计算量并没有减少，只是拆成了几次较小的计算。

## 3. 训练为什么要存下所有层的激活

下一种方法针对的是另一件事：一层一层之间存了多少激活。讲义先对比训练和推理：

- 训练时，我们需要存储所有层的激活。
- 推理时，我们不计算梯度，所以只需要存储当前层的激活。

原因在第 7 天：反向要算对权重的梯度，而那一次矩阵乘法用到了这一层的输入激活。所以前向经过的每一层激活，都要留到反向用。推理不求梯度，算完一层就可以丢掉上一层的激活。

讲义再一次放出深度网络的图：

![L 层、宽为 D 的深度网络：线性层与 ReLU 交替，激活形状为 B×D](https://raw.githubusercontent.com/stanford-cs336/lectures/main/images/deep-network.png)

*官方讲义图：绿色竖条是激活，形状为 \(B \times D\)；紫色方块是线性层的权重，形状为 \(D \times D\)。训练时，这些绿色竖条都要为反向保留下来。*

接着讲义写“显存占用是”（The memory usage is），并用同一组数字，既按公式记账，也实际测一次：

```python
B = 64     # Batch size
D = 1024   # Dimensionality
L = 16     # Number of layers

x = torch.randn(B, D, device=cuda_if_available(), requires_grad=True)
activation_memory = 2 * B * D * L  # @inspect activation_memory

model = DeepNetwork(dim=D, num_layers=L).to(cuda_if_available())
memory = get_max_memory_usage(lambda: model(x).sum().backward())
```

`activation_memory` 仍是上面那份按公式算出的 2,097,152 字节。`get_max_memory_usage` 则是实际运行一次前向加反向，记录峰值显存；这个实测值要在有 GPU 的环境里跑出来，讲义源码里没有写出数字，它还包含参数等其他占用，所以不要把它和公式里的激活显存当成同一个数。

然后讲义问：能不能减少它？（Can we reduce this?）

## 4. 激活检查点：用计算换显存

讲义先给这一招的三个名字，它们指的是同一件事：

> Activation checkpointing = gradient checkpointing = rematerialization

核心想法（Key idea）有两条：

- 前向：只保留一部分层的激活
- 反向：从最近的检查点出发，把缺少的激活重新算出来

哲学（Philosophy）：用计算换显存（tradeoff memory for compute）。

讲义用两行注释画了一个示意：

```python
# Store all activations:    x g1 h1 g2 h2 g3 h3 g4 h4
# Activation checkpointing: x    h1    h2    h3    h4
```

第一行是存下全部激活，第二行是激活检查点，只留下 \(x, h_1, h_2, h_3, h_4\)。讲义没有单独解释 \(g\) 和 \(h\) 各指什么。对照上面那张图，可以这样读（这是对照图的理解，不是讲义原话）：一个 `Block` 是线性层接 ReLU，线性层之后、ReLU 之前会多出一个中间结果；\(g\) 可以看作这种块内的中间激活，\(h\) 可以看作每一块的输出。检查点只保留块与块之间的边界，块内的中间激活在反向时再重算。

实现上，讲义写了一个带检查点的深度网络，和 `DeepNetwork` 一样，只是每一层都包在 PyTorch 的检查点里：

```python
class DeepNetworkCheckpointed(nn.Module):
    """Same as DeepNetwork, but with activation checkpointing."""
    def __init__(self, dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([Block(dim) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply all the layers sequentially
        for layer in self.layers:
            # KEY: only store activations at checkpoints, recompute the rest
            x = torch.utils.checkpoint.checkpoint(layer, x)
        return x
```

关键在那一行注释：只在检查点处存储激活，其余的重新计算。然后讲义用同样的方式测一次峰值显存：

```python
model = DeepNetworkCheckpointed(dim=D, num_layers=L).to(cuda_if_available())
checkpointed_memory = get_max_memory_usage(lambda: model(x).sum().backward())
```

课堂上会对比 `memory` 和 `checkpointed_memory` 两个实测值。讲义源码里没有写出这两个数，今天只要记住方向：检查点版本省显存，代价是反向时多做了重算。

## 5. 检查点放多密

讲义接着问：还能不能再减少，尤其是对很深的网络（\(L\) 很大）？它又画了一张示意，这次看的是层与层之间：

```python
# Store all layers:   | h1 h2 h3 h4 h5 h6 h7 h8 h9 |
# Store no layers:    |                            |
# Store some layers:  |    h3       h6          h9 |
```

三行分别是：每层都存、一层都不存、只存一部分层（这里存了 \(h_3, h_6, h_9\)）。

于是问题变成：多久设一个检查点？（How frequently to checkpoint?）讲义给出三种情况：

- 如果存储每一层的激活，那么激活显存是 \(O(L)\)，并且没有重计算。
- 如果一层激活都不存，那么激活显存是 \(O(1)\)，而计算是 \(O(L^2)\)（每一层都要从头重新计算）。
- 如果每隔 \(\sqrt{L}\) 层存储一次，那么激活显存是 \(O(\sqrt{L})\)，重计算是 \(O(L)\)。

下面两段是帮助理解这三条的推导，讲义本身没有写出这些求和：

- **一层都不存，为什么是 \(O(L^2)\)？** 反向走到某一层，需要这一层的输入激活，只能从输入 \(x\) 开始重新前向算到这里。算到第 1 层附近大约要重算 1 层，算到第 \(L\) 层附近大约要重算 \(L\) 层，加起来 \(1 + 2 + \cdots + L = O(L^2)\)。显存几乎不随深度增长，但计算随深度平方增长，网络一深就不划算。
- **每隔 \(\sqrt{L}\) 层存一次，为什么是 \(O(\sqrt{L})\) 显存、\(O(L)\) 重计算？** 把 \(L\) 层分成大约 \(\sqrt{L}\) 段，每段长约 \(\sqrt{L}\)，只在每段的末尾存检查点，所以存下的份数是 \(O(\sqrt{L})\)。反向处理某一段时，从上一个检查点把这一段前向重算一遍，长度约 \(\sqrt{L}\)；这样的段有约 \(\sqrt{L}\) 个，合起来重算约 \(\sqrt{L} \times \sqrt{L} = L\) 层，也就是 \(O(L)\)。这相当于在原来的前向之外，大约多做一遍前向，换来激活显存从 \(O(L)\) 降到 \(O(\sqrt{L})\)。

这就是“用计算换显存”的具体样子：检查点越稀，显存越省，重算越多；\(\sqrt{L}\) 是讲义挑出的折中点。

## 6. 第 2 讲小结

`main()` 在这两种显存优化之后，给第 2 讲做了一个小结，共六条：

- 一切都是张量上的运算（参数、梯度、激活、优化器状态、数据）
- einops：思考张量运算的更好方式
- 一步训练 \(6 \times\)（数据点数）\(\times\)（参数量）个 FLOPs
- 算术强度 / 屋顶线分析：计算受限还是内存受限？
- 矩阵乘法是计算受限的，逐元素运算是内存受限的
- 梯度累积、激活检查点：减少显存，以便使用更大的批次大小

对照这几天的笔记：第 4 天讲张量和精度，第 5 天讲 einops 和 FLOPs，第 6 天讲算术强度和屋顶线，第 7、8 天讲梯度 FLOPs 里的那个 6 和训练步的显存，今天是最后一条。小结的最后一条也把今天两种方法的目的说得很清楚：减少显存，以便使用更大的批次大小。

---

## 今天可以先停在这里

如果抓住了下面几条，今天就够了：

- 大批次能提高训练稳定性，但激活显存 \(2 \times B \times D \times L\) 随 \(B\) 成正比增长，可能放不下。
- 梯度累积：在 micro batch 上算梯度，累加起来（不清零），每经过 \(\text{batch\_size} / \text{micro\_batch\_size}\) 步才更新参数并清零梯度。例子里 micro batch 是 \(B/4\)，同时存在的激活显存降为四分之一。
- 训练要为反向保存所有层的激活；推理不算梯度，只需要当前层的激活。
- 激活检查点（也叫 gradient checkpointing、rematerialization）：前向只保留一部分层的激活，反向从最近的检查点重算缺少的激活。哲学是用计算换显存。
- 检查点频率：每层都存，显存 \(O(L)\)、无重算；一层不存，显存 \(O(1)\)、计算 \(O(L^2)\)；每隔 \(\sqrt{L}\) 层存一次，显存 \(O(\sqrt{L})\)、重计算 \(O(L)\)。

## 5 分钟自测

先不要往回翻，用自己的话写一写：

1. 讲义说大批次有什么好处，又会在显存上遇到什么问题？梯度累积的三条做法分别是什么？例子里 `micro_batch_size = B / 4`，按公式算，激活显存从多少字节变成多少字节？
2. 训练和推理在“要不要存下所有层的激活”上有什么不同，为什么？讲义给激活检查点列了哪三个名字？它的核心想法和哲学分别是什么？
3. 检查点放多密的三种情况，激活显存和重计算分别是什么量级？梯度累积和激活检查点，一个动的是批次，一个动的是激活，请分别说清楚它们怎样省显存、计算量有没有变化。

写完发给我，我们对照讲义对一下。第 2 讲到这里结束。下一段是第 3 讲 [`lecture_03.pdf`](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf)（Everything You Didn't Want to Know About LM Architecture and Hyperparameters），从这份 PDF 的开头开始。
