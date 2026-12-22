# 第 6 周：对称张量与等变多项式
在实数域上，$\operatorname{Sym}^k V$ 可实现为张量积中置换不变的子空间。
$$
\mathcal P_G^k(V,W)\cong\operatorname{Hom}_G(\operatorname{Sym}^k V,W).
$$
## 习题
证明二次情形的同构。
## 解答
齐次二次多项式 $F$ 的极化 $B(u,v)=(F(u+v)-F(u)-F(v))/2$ 是唯一满足 $B(v,v)=F(v)$ 的对称双线性映射。极化公式说明 $F$ 等变当且仅当 $B$ 等变。张量积的泛性质给出对应交织算子，且反对称部分被消去。
## 网络联系
$SO(3)$ 下 $\operatorname{Sym}^2 V_1=V_0\oplus V_2$，故单向量的二次向量输出只能为零，而标量输出可以是 $\|v\|^2$。