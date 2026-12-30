# CS336 第 10 天：从原始 Transformer 到归一化

建议用时：约 25 分钟阅读，留 5 分钟做文末自测。

材料来源：Stanford CS336 Spring 2026 官方讲义 [`lecture_03.pdf`](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf)（Everything You Didn't Want to Know About LM Architecture and Hyperparameters）第 1–19 页。第 9 天结束了第 2 讲。今天从第 3 讲开头进入架构：先对照原始 Transformer 和作业里实现的现代变体，再看各大模型在归一化上已经比较一致的选择。第 20 页开始讲激活函数，今天先停在归一化的小结。课程总入口：[cs336.stanford.edu](https://cs336.stanford.edu/)。

这一段引用的论文：

- 原始 Transformer：[Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- LayerNorm：[Ba et al., Layer Normalization](https://arxiv.org/abs/1607.06450)
- RMSNorm：[Zhang and Sennrich, Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- pre-norm 与 post-norm：[Xiong et al., On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- 归一化与 warmup：[Nguyen and Salazar, Transformers without Tears](https://arxiv.org/abs/1910.05895)。幻灯片写作 “Salazar and Ngyuen 2019”，作者顺序和拼写与论文页不完全一样，指的是这一篇。
- 算子的 FLOPs 与运行时间：[Ivanov et al., Data Movement Is All You Need](https://arxiv.org/abs/2007.00072)。幻灯片写作 Ivanov et al 2023，表中的数字与这篇论文一致。
- 各种改动是否站得住：[Narang et al., Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972)。幻灯片写作 Narang et al 2020。

---

## 先把今天放回主线

第 2 讲一直在给训练记账：张量、FLOPs、算术强度、一步训练的显存，以及梯度累积和激活检查点。第 3 讲换了一个问题：模型本身长什么样，超参数怎么定。今天只走完开头和归一化，不把 67 页一次看完。

讲义第 2 页写下这一讲的学法：

- 最好的学习方式是动手经验（the best way to learn is hands-on experience）
- 第二好的方式，是试着从别人的经验里学习（the second best way is to try to learn from others’ experience）

作业里已经实现过一个简单的现代 Transformer。这一讲是第二种学法：对照许多已经发布的稠密模型，看它们哪里相同、哪里不同。

今天可以按三类来记：

- **Mechanics**：原始 Transformer 的位置编码、FFN 和归一化分别是什么；作业实现改了哪四处；pre-norm 和 post-norm 的 LayerNorm 各放在哪里；LayerNorm 和 RMSNorm 的公式差在哪；为什么许多实现去掉了 bias。
- **Mindset**：架构选择不必只靠自己试。看别人已经发布的模型和论文，能看出哪些选择已经形成共识。
- **Intuitions**：归一化尽量不要挡在残差主干上；RMSNorm 省下的不是大部分 FLOPs，而是数据搬运带来的运行时间；FLOPs 不等于运行时间。

## 1. 原始 Transformer，和作业里的现代变体

第 3 页把起点放在“原始”Transformer，并列出标准结构里的三个选择：

- 位置编码：正弦和余弦（Position embedding: sines and cosines）
- FFN：ReLU
- 归一化：post-norm，LayerNorm

![第 3 页：原始 Transformer，以及正弦位置编码、ReLU 前馈和 post-norm LayerNorm](figures/day10-p03-original-transformer.png)

*官方讲义第 3 页。左侧是编码器–解码器结构；右侧写出位置编码公式，以及带 bias 的 FFN：\(\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2\)。*

第 4 页对照作业里实现的简单现代变体，列出四处不同：

- LayerNorm 放在 block 的前面（LayerNorm is in front of the block）
- 旋转位置编码（Rotary position embeddings, RoPE）
- 前馈层用 SwiGLU，而不是 ReLU
- 线性层（以及 layernorm）没有 bias（常数）项

![第 4 页：作业实现的现代变体，归一化在子层之前，注意力里带 RoPE，前馈是 SwiGLU](figures/day10-p04-modern-variant.png)

*官方讲义第 4 页。右侧 block 里，Norm 在 Causal Multi-Head Self-Attention 之前，也在 Position-Wise Feed-Forward 之前。讲义接着问：为什么选这些？你又该选什么？*

这四处里，今天只展开归一化和 bias。RoPE 从第 30 页开始，SwiGLU 从第 20 页的激活函数开始。

## 2. 为什么要对照许多模型

第 5–6 页用一堆技术报告说明：仅 2024–2025 年，就有超过 19 个新的稠密模型发布，其中许多只是小的架构改动。第 6 页的标题带着一句反问：今年发布的 LLM 不会有那么多吧？

第 7 页给出这一讲的做法：看稠密架构上的数据，从其他模型和论文里学习。要谈的是许多主要的架构和超参数变体，并带着三个问题：

- 这些模型有什么共同点？
- 哪些部分在变？
- 我们能从中学到什么？

第 8 页列出覆盖范围：

- 常见架构变体：激活函数与 FFN、注意力变体、位置编码
- 哪些超参数重要、哪些不重要：\(\mathrm{ff\_dim}\) 是多少？多头的维度是否总是加起来等于模型维度？词表有多大？
- 稳定性技巧（Stability tricks）

第 9 页把镜头对准核心架构，并给出高层看法：

- “LLaMA-like” 架构占主导
- 这些年的趋势，例如 QK-norm、Hybrid attention

![第 9 页：稠密模型对照表，以及 LLaMA-like 架构占主导、近年出现 QK-norm 和 Hybrid attention](figures/day10-p09-architecture-survey.png)

*官方讲义第 9 页。表里按模型列出归一化、位置编码、激活函数等列。今天先看归一化这一列所代表的选择，不要求把表中每个模型记下来。*

## 3. Pre-norm 与 post-norm

第 10 页的标题是 Pre-vs-post norm，副标题是：这是大家（在 2024 年）都同意的一件事。

![第 10 页：左图是 post-norm，LayerNorm 在残差相加之后；右图是 pre-norm，LayerNorm 在子层之前](figures/day10-p10-pre-vs-post-norm.png)

*官方讲义第 10 页，图来自 Xiong 2020。左图标题对应 Post-LN，右图对应 Pre-LN。*

怎么读这张图：每个小图左侧的灰色竖条是残差主干。左图里，Multi-Head Attention 或 FFN 的输出先和这条主干相加，LayerNorm 放在相加之后，所以归一化落在主干上。右图里，LayerNorm 放在进入子层之前，相加发生在归一化之后，灰色主干可以不经过 LayerNorm 直接往上走。

讲义的要求是：把 LayerNorm 安排成不影响主残差信号路径（Set up LayerNorm so that it doesn’t affect the main residual signal path）。括号里的 “on the left” 指的是每个小图左侧的那条灰色主干，不是说左边那张 post-norm 图。这一点是对照图来读的，讲义没有单独解释这个括号。

结论写在下面：几乎所有现代语言模型都用 pre-norm，但 BERT 是 post-norm。还有一个有点好笑的例外是 OPT350M，讲义说不知道它为什么是 post-norm。

第 11 页给出数据。左边是 Salazar and Nguyen 2019 的英越开发集 BLEU，右边是 Xiong 2020 的验证损失和 BLEU。

![第 11 页：pre-norm 与 post-norm 的训练曲线，来自 Salazar and Nguyen 2019 和 Xiong 2020](figures/day10-p11-pre-post-norm-data.png)

*官方讲义第 11 页。左图比较多种 pre-norm 设置和 PostNorm+LayerNorm；右图比较有无 warmup 时的 Pre-LN 与 Post-LN。*

第 12 页问：为什么会这样？两边各给了一种解释：

- 梯度衰减（Gradient attenuation），Xiong 2020
- 梯度尖峰（Gradient spikes），Salazar and Nguyen

![第 12 页：左图是各层 FFN 中 \(W^1\) 的梯度期望，右图是训练过程中的全局梯度范数](figures/day10-p12-gradient-explanations.png)

*官方讲义第 12 页。左图里，Post-LN 在较深层的梯度期望明显高于 Pre-LN；右图里，PostNorm+LayerNorm 的梯度范数出现更明显的尖峰。*

讲义对“当初为什么说 pre-norm 好”和“今天为什么还用它”做了区分：

- 最初说出的优点，是可以去掉 warmup（Original stated advantage – removing warmup.）
- 今天看重的是稳定性，以及大网络可以使用更大的学习率（Today – stability and larger LRs for large networks）

第 13 页讲更新的做法：double norm，或 non-residual postnorm。问题是：如果把 LayerNorm 放在残差流里不好，为什么不把 post-norm 放到残差流外面？

![第 13 页：左图的 LayerNorm 在残差相加之后；右图在子层前后各有归一化，相加之后的主干上没有 LayerNorm](figures/day10-p13-double-norm.png)

*官方讲义第 13 页。*

对照图可以这样读（左右分别叫什么，讲义没有在图下标注，下面是看图的理解）：左图仍是相加之后再做 LayerNorm，归一化在残差主干上。右图在每个子层的前面和后面都有 LayerNorm，但这两个归一化都在分支上，相加之后的主干不再经过 LayerNorm。讲义列出的近期模型是 Grok、Gemma 2；并写明 Olmo 2 只做 non-residual post norm。

## 4. LayerNorm 与 RMSNorm

第 14 页比较两种归一化。

原始 Transformer 用 LayerNorm：在 \(d_{model}\) 上归一化均值和方差。

$$
y = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}} * \gamma + \beta
$$

幻灯片列出的代表模型：GPT3/2/1、OPT、GPT-J、BLOOM。

许多现代语言模型用 RMSNorm：不减均值，也不加 bias 项。

$$
y = \frac{x}{\sqrt{\|x\|_2^2 + \epsilon}} * \gamma
$$

代表模型：LLaMA 系列、PaLM、Chinchilla、T5。

第 15 页问为什么用 RMSNorm。现代的解释是：它更快，而且效果一样好。

- 运算更少（不用计算均值）
- 参数更少（没有要存储的 bias 项）

讲义随即问：这个解释说得通吗？并给出 Ivanov et al. 的表：张量收缩（矩阵乘法一类）占 99.80% 的 FLOPs，统计归一化占 0.17%，逐元素运算占 0.03%。结论是：矩阵乘法占了 FLOPs（以及内存）的绝大部分。如果只看 FLOPs，少算一个均值、少存一个 bias，似乎不该有多大影响。

第 16 页给出这一段最重要的提醒：FLOPs 不是运行时间（FLOPS are not runtime）。同一张表补上了运行时间占比：

| 算子类别 | FLOPs 占比 | 运行时间占比 |
| --- | --- | --- |
| 张量收缩 | 99.80% | 61.0% |
| 统计归一化 | 0.17% | 25.5% |
| 逐元素运算 | 0.03% | 13.5% |

![第 16 页：统计归一化只占 0.17% 的 FLOPs，却占 25.5% 的运行时间；右侧标出各算子的 FLOPs 和 FLOP 与访存之比](figures/day10-p16-flops-vs-runtime.png)

*官方讲义第 16 页，来自 Ivanov et al.。讲义注明：左上角的 “43G” 是 FLOPs，右上角的 “153” 是 FLOP 与内存之比。*

所以 RMSNorm 仍然可能重要，原因是数据搬运（data movement）。这和第 6 天的算术强度是同一类想法：运算次数少，不代表在机器上花的时间少。

第 17 页说，论文里已经看到 RMSNorm 在运行时间上的收益，而且令人意外的是，效果上也有收益。

![第 17 页：Narang et al. 的对照表。RMS Norm 一行的 Step/s 为 3.68，Final loss 为 1.821](figures/day10-p17-rmsnorm-validation.png)

*官方讲义第 17 页，来自 Narang et al. 2020。Vanilla Transformer 的 Step/s 是 3.50，Final loss 是 1.838。RMS Norm 的 Step/s 是 3.68，Final loss 是 1.821，SGLUE 是 75.45，对照行是 71.66。*

## 5. 更一般地去掉 bias，以及归一化小结

第 18 页把去掉 bias 推广开：大多数现代 Transformer 没有 bias 项。

原始 Transformer：

$$
\mathrm{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

大多数实现（如果不是 gated 的）：

$$
\mathrm{FFN}(x) = \sigma(xW_1)W_2
$$

讲义给出的理由是：内存（和 RMSNorm 类似），以及优化稳定性。

第 19 页是 LayerNorm 这一段的小结：

- 基本上所有人都做 non-residual norm，而且常常是 prenorm
  - 直觉：保留残差连接的好处
  - 观察：梯度传播更好，尖峰更少
  - 有人在残差流外面再加一个归一化
- 大多数人用 RMSNorm
  - 实践中和 LayerNorm 一样好
  - 但要搬运的参数更少，从而节省墙上时间（wallclock time）
  - 人们更普遍地去掉 bias，因为计算和参数之间的这笔交换并不划算

---

## 今天可以先停在这里

如果抓住了下面几条，今天就够了：

- 原始 Transformer 用正弦位置编码、ReLU 前馈，以及 post-norm 的 LayerNorm。作业里的现代变体改为：归一化在 block 前面、RoPE、SwiGLU、线性层和 layernorm 没有 bias。
- 这一讲的学法是对照许多已发布模型，看共同点、变化，以及能学到什么。高层看法是 LLaMA-like 架构占主导。
- pre-norm 把 LayerNorm 放在子层之前，不让它挡在残差主干上。几乎所有现代语言模型用 pre-norm；BERT 和 OPT350M 是讲义点出的 post-norm 例外。最初的理由是去掉 warmup，今天更强调稳定性和大网络上更大的学习率。
- 较新的做法把归一化放到残差流外面，包括 double norm 或 non-residual postnorm。讲义点到 Grok、Gemma 2，以及只做 non-residual post norm 的 Olmo 2。
- LayerNorm 减均值、除以标准差，并有 \(\gamma\) 和 \(\beta\)。RMSNorm 不减均值、不加 bias。它更快，实践中效果相当；原因主要不是省 FLOPs，而是少搬数据。统计归一化在 Ivanov 等人的表里只占 0.17% 的 FLOPs，却占 25.5% 的运行时间。
- 大多数现代实现也去掉线性层的 bias，理由是内存和优化稳定性。

## 5 分钟自测

先不要往回翻，用自己的话写一写：

1. 原始 Transformer 在位置编码、FFN 和归一化上分别选了什么？作业里的现代变体改了哪四处？这四处里，今天展开的是哪一些，哪些留到后面？
2. pre-norm 和 post-norm 的 LayerNorm 各放在哪里？为什么说要把归一化安排成不影响残差主干？讲义怎样区分 pre-norm 最初的优点和今天使用它的理由？第 13 页的新做法想把归一化放到哪里？
3. LayerNorm 和 RMSNorm 的公式差在哪两处？如果矩阵乘法占了 99.80% 的 FLOPs，为什么 RMSNorm 仍然可能更快？讲义用哪一句提醒 FLOPs 和运行时间的关系？去掉 bias 的理由是什么？

写完发给我，我们对照讲义对一下。

下一次学习按隔天交替先回到 CS329Z，从第 1 讲第 33 页 “Reasoning and Planning” 继续。下一次 CS336 从第 3 讲第 20 页 “Activations” 继续。
