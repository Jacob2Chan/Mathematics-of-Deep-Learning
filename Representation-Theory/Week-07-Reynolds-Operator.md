# 第 7 周：Reynolds 算子与有限群普适逼近
设 $G$ 有限，$V,W$ 为有限维实表示。
$$
(\mathcal RF)(v)=|G|^{-1}\sum_{g\in G}\rho_W(g)F(\rho_V(g^{-1})v).
$$
## 习题
证明该算子是等变映射空间上的投影，保持多项式次数上界，并证明等变多项式在紧致不变集上的连续等变映射空间中一致稠密。
## 解答
定义 $\Pi(g)F=\rho_W(g)F\circ\rho_V(g^{-1})$。由左乘重排，$\Pi(h)\mathcal R=\mathcal R$；不变向量被 $\mathcal R$ 固定，故 $\mathcal R^2=\mathcal R$。线性变量替换和有限求和不增加次数。
平均任意正定内积得到不变范数。对紧致不变集 $K$ 上的连续等变 $F$，Stone–Weierstrass 定理给出逐坐标多项式逼近 $P$。令 $Q=\mathcal RP$，则 $\|Q-F\|_{\infty,G}\leq\|P-F\|_{\infty,G}$。有限维范数等价，结论成立。
## 网络联系
多项式稠密性不自动证明某个固定网络架构普适；还需证明架构能实现或逼近相应多项式。