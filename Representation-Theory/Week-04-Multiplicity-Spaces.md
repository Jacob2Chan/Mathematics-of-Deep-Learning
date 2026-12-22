# 第 4 周：重数空间与等变线性层
在复数域上，有限群表示可写成 $V=\bigoplus_\lambda M_\lambda\otimes V_\lambda$，其中 $V_\lambda$ 两两不同构且不可约。
## 习题
若 $W=\bigoplus_\lambda N_\lambda\otimes V_\lambda$，证明交织算子具有形式 $A=\bigoplus_\lambda A_\lambda\otimes I$。
## 解答
选取重数空间的基，将交织算子写成不可约表示之间的块矩阵。Schur 引理说明不同类型间的块为零，同类型间的块为恒等映射的标量倍。因此 $A_\lambda:M_\lambda\to N_\lambda$ 任意，维数为 $\sum_\lambda\dim M_\lambda\dim N_\lambda$。
## 网络联系
等变线性层混合相同类型的通道，而不任意混合不同不可约类型。