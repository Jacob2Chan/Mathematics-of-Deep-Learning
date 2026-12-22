# 第 8 周：紧群与 Haar 测度
紧 Hausdorff 拓扑群具有唯一正规化 Haar 概率测度，左右平移不变。
$$
(\mathcal RF)(v)=\int_G\rho_W(g)F(\rho_V(g^{-1})v)\,d\mu(g).
$$
## 习题
证明 Reynolds 投影、不变内积的存在及完全可约性。
## 解答
被积函数联合连续，紧致性保证积分关于输入连续。令 $g=hk$，利用左平移不变性得到 $(\mathcal RF)(hv)=h(\mathcal RF)(v)$。等变函数被固定，故为投影。
定义 $\langle v,w\rangle_G=\int_G\langle gv,gw\rangle_0d\mu(g)$。正定性来自可逆性和紧致性；右平移不变性保证内积不变。若 $U$ 不变，则 $\langle gv,u\rangle_G=\langle v,g^{-1}u\rangle_G=0$ 对 $v\in U^\perp$ 成立，故 $U^\perp$ 不变，归纳得完全可约性。
## 普适逼近
第 7 周的证明以 Haar 积分替代有限求和即可推广；多项式仅有有限个系数，积分不增加次数。
## 网络联系
适用于 $SO(3)$、$O(3)$，但不能直接用于非紧群 $SE(3)$。