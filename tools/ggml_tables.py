"""Exact GGML IQ lookup tables + pre-expanded FP16 LUT builder for CHNC3RCO.

Raw 32 KiB GGML table blob offsets:
  0x0000 (1,024 B): iq3xxs_grid[256] (u32)  — 4 uint8 magnitudes per u32
  0x0400 (2,048 B): iq3s_grid[512]   (u32)  — 4 uint8 magnitudes per u32
  0x0C00 (2,048 B): iq2xxs_grid[256] (u64)  — 8 uint8 magnitudes per u64
  0x1400 (4,096 B): iq2xs_grid[512]  (u64)  — 8 uint8 magnitudes per u64
  0x2400 (8,192 B): iq2s_grid[1024]  (u64)  — 8 uint8 magnitudes per u64
  0x4400 (8,192 B): iq1s_grid_gpu[2048] (u32)

Pre-expanded 34,816 B FP16 LUT blob (for the 5 CHNC3RCO MoE expert formats):
  u32 off    0 ( 512 u32 =  2,048 B): iq3xxs_h4[256]  (uint2 = 4 x f16)
  u32 off  512 (1024 u32 =  4,096 B): iq3s_h4[512]    (uint2 = 4 x f16)
  u32 off 1536 (1024 u32 =  4,096 B): iq2xxs_h8[256]  (uint4 = 8 x f16)
  u32 off 2560 (2048 u32 =  8,192 B): iq2xs_h8[512]   (uint4 = 8 x f16)
  u32 off 4608 (4096 u32 = 16,384 B): iq2s_h8[1024]   (uint4 = 8 x f16)
"""
import base64
import hashlib
import zlib
import numpy as np

GGML_TABLES_SHA256 = "115ae9b9363c0d34bd829b90307bde20a92cea5389578faebfc9e8ace0c8016f"

_B85 = (
    "c-rlo%W~_uu7+(nDcj|^EU7YKRR)sEGiI1^-v6=A_X7lViQTKa_nz!ikryJF5<w7mKwd8|FE8)F9e8_tdHDdo-+b^Lc>CbY&5!Sw"
    "mrvl0&j+A~-+{OHx0la%pZE^E-QQmBpEDAD?!eodBYX$mKHgtGfN$XKlQZ!7{cf1Q0WJCte7<x2{Q>Gbr~AwO&iV5WEq9*3^ZX~z"
    "f3hy{`T6qs@%3{5`eOd~%N_UvKJMQyZ(rX=@rRQyl0}Zlu+6Z{+Z`w<ZF8bnhc@~C?iZp;v-Q#7%LiBAzWMjUfVYp2x34?!#WhrX"
    "0xzGy`{&yo_<}ia-=B<sfdVGool)Y>o3qfECRTmD`=apQ78a?HXUr4@`e^A7P<;dN+?cHCZ-(6&t^-~ph<DiJglqTrHy6Sk`24uT"
    "MgXpVza!E6C*zXrH)G%L@bdlh?wftFo%^OGN_h71`Ndcf-g^<CK6e)R0<<*-joXmGg21;kOb3EOtarwcgh}!fia$R-KcVdH>qDOp"
    "nELU7LVQUZjC1$T56%E80J*5hH_GyETS8%guXj{}?=0|nha4Vx`$Utz?(9$_pQco3(p?(xE-m=b`2~R$1w%`}1n+N<!|XSs-WkQ#"
    "^+AIm_>LNb_WLf4{(Sq8QhveJZ)4{D{e@LuzP^C_mlWXbOCRLK_jfpGJNy!LnuxG`(=Xp9VOayjd}D@EXcr6=LYFDLv{8$RGFdDH"
    "e2ZZ(Umq+X&fLw4Wo_spEcyE0a~yzI-~!yrzyWv#&cL-iZ~!jA@yPcxL%;>N0S6`@h2Y9KZ~)O6xD|x@yaMNf`~Y0aB1hl`9FB|u"
    "XBIuM=mmJa`Qn;=0d9qmBX9){uZ+KnsMq}&cs=tSxB&-<J&NEPX91tX;mEpd;PtqF1rBWH2wZ{lnehwb!0pPt8_(W+v&X}Ee*+F|"
    "`V71t+4Pxl;82(#3eV!=E0h9P;0RL==L<Alc!aSlV>ixx4u>mvIUlb~;e5NA1hmVuB=O2Ma0QM>zF!!>I71IEj>EYy_u%Y1T!33)"
    "Hf+&$4{Yn8?XdiT<+bbqlqQISKcXSSat02sTpt-f`hW!WDq-Dt?&d<%=K|aSh&-HuR|)d`dN=}?3)ff1ZjMYGWEV!IK0JK50c;HV"
    "_<lyBSH9o4i`KzOFrV!MLTKSTigA^4To}DLVcPNW-~=LU&~km@`t=G;SJvQszB2D>8$hzgAyE!-hs%-kneS{2Wi@3xn082tl7K6p"
    "c6m0e+C29GR7y%EHG))AiPwv(fyDocI89*@-Rq?&uEesp-D`EegY6<_vVF1O^;{SWinB>yPp|}lj=$cH&TRDh^#-uP*YnK{Ko4AG"
    "O^2h+I7=YM<16~jLr{D<zFw~`Bs9s4MNdIEDv!|4Tw^$wn=~A%Fd#O<ni$df!kV0KGN>zST}?A#-0S7S`6_Lfu;KWt8{84X&{-qy"
    "V3L-ExN~q~4{mx#%ndTkl#Vwkip=IZD~zlZwLMA`4z?px5sa3NBGT*44O$u~Y3RdtF<w`&y=f228z+vU%vP4-@gQqrr5CPmBIj(%"
    "h}Ia>4#IT7g0AP|8IXrU=UD3kS2#oc`FuHEh2X{+OFNuhk<m5ixtY|^Gjk;J8WI570Jrzz5JF%#XLB7gdwDKgr<tM=BZ<p|E}~cl"
    "ap4+}N*?8fQ5{s~EbTcS-9aHH)Sv6yt9dCIkv1bOmB7UkC^jc1QkZhSNdjCRZfEmYHyIk6f4#y0S>Ew_#(}XOp6qZlX(40ik++3<"
    "vrKcx<_N*Y9lnF?dUb>{STXP-?|d*#my|9tMVXuo`S@yTd_h%>$@1d2y{Q1&bObMI#2p?GTfvDp0AK~U&KD@X$OB0;Iq6BbaW&;V"
    "OM$T*^ie{(GWmLN_kXnyE)r|LqRDa@rr>D6Ron#2RUdfDb1(zdL#M8&%vB4(KJK2m2W0?cg7I>d*WaJ7I3S`*aq?#mjppp(m%@!X"
    "eT4~IK~9PZC<|gaK)BrctD?+J-uo)|A@?8)xP-w;1COR`@PsIXNTo`zCQ8<UeFP9}*Q`b)oXU~QIi>YLF6VSg4<E>z2Xi^6Q<<=x"
    "nEjl%@Zr2dnB$z|yCX~mwun>OED(tE8u1J{t_^WoB3~?!^n{J&)q*(|&atzc%9LDi<btPs&v{8;4nlJfoP9jmR`hsUaw>^I$;rr%"
    "ILFsq)>&>i)~FDR=Ug`7TeMx|LR~J@EE!eSwg>Wz!X8_&X3NMxKHtm_8Jp6d80->uwk#Q*{fQKee#~G;UmkkE@GLej7#<KSRnkvs"
    "B>-D#Aqba|J#3n1D=!36ttGTPh05f#RQ+7et~N`7EOmEQvC7I>P_|iT*DSbn3RY)7o2D%VS}a00U9i%q%Gn=+F1!fkscWBBR*;G|"
    "2lJ|gW(7$bMJcp~`WGprRL-ZB`r0~+U74b+6e>Sftdw0NLWk^Xp<tmYb;icRT`3oq?gTj9xtMEt&e^zPXSKPi<7@WJ3Y<fc-C9Dc"
    "O?)$Y=VK~M>ue7?^IaEGT6z{|Nm<tvJ{Oi7Z(Q~M$`Ep18HBHu{h#Y}S{g`7;jtFXcSFhky?U}`*okmb2?&j?5(!&8RjWQNU1gP6"
    "Q5ko#OC8KB4_Mto;X?7dxlo@=U<otM;fmZxJuu8-YoY7KYZlhpcrHFZ9ySRSvAYI3qf$t#P^DQl>Xz-#k}C|YUMIT>mR-&o`7h&t"
    "3FF)FT|He&YXsYTAg5K7JguXl>+V0v7gkPk;gEt5SFxF(^f)?g!~G@-&4lN2-iG^acu(u7b1Gr}=LU05Kcmdg4R6DFFklnLD<jrX"
    "VP;55YYFB2I3Eg&f9$1CC24sY-hYI3SNoZ<>6BIs{t@P%<y9MRnbMl^DZ>3m073Fr5aAl;yz61u-*`1&Zk30vlGvYlScKZO*P16q"
    "lJzV<JLRpWyQ|2#xQxf?Koxx1g8QtMMdXzt$SIfc{3y>0o;(Trr%l*@8t!AODXkSNt)w+8m}j}ON<CA!U|mXU1&q&D5z{irKC<{_"
    "uzHXd<fn?7(}S>Ibu)AzDA+1;P!yY)^Vl>eoeKpI%AYEFRq&GM<`R6Kh54-kY{UE}|5bEc=D*USM|p6Nysq-*gllU!!Re=lQ&NLX"
    "xPMyU)Fh|o)%l@8J<GE_l>RiZ$g^|tu*n%xH6c5X1bJnEODDX@$33kor9qBAB{|C_Eh+PJnU@zk@ULaogM2<jnATxBbT)M6kNJLZ"
    "D5XvQU(RVA{^oih{k^&%2GcssRLj{qkhBg1KO9Na6E2ZOU9oX2r3$MV+1AknH`3b8Rm%-3(%NlR+MYY4wWa@XP-$iER?ICOR*uZp"
    "GyCem{&rncvfx~uz^N{omK2tv!!p`}cUk9zWu)}D?)l*eOLHNu#rwlCrZt-@vmNv7AoDf@D4fe~4b?Ml9cNlEQyT`(tzwi*$C~Rd"
    "b6PYO;=<bkezD3lQY1a6v~<kLoka1Wb6u9pd5h?&1244Knyl0?9^ID>jqHU*j?^IKrGwA4!4b+_D@wOvSAd$!n$ypvDE5|!$8M`l"
    "XAiio_hLh*yx!P0U_^2f8-5lzYQ0#TW0_bP6c&)51elqDX%lerD)8jG*3#=fuS4@6>e15Pngds{NH;W(y~g1jGF>-_N*<Zx=~Im$"
    "5$Z}X2`3og<rH`PTr?#Y&Q*nY78uKha&@1@O_pw5WE)j8eC;`ahNf2!6K3qT;tINGWaV;p?JO=Xo5q=nxv{5ef~RtG(_Y9MwW^}c"
    "c`f21hKkX!Ei&j_>+RFbv~^}Zms)9IAV#FqY?cv{SSI&*fucn83Ui0ar<ZdC{_<GO$l~~4t^cFFziP7ngML8m1Ejo?{D0aP_)q%*"
    "(Tz^)a`d$Ht$)=g$fvYUtfDO4FzTQ75sC)>C@XWS9j?FZFGOU|dCmB+ng4d*A-cdR|Ghp${zE@von6h1$CMuTDI#l1d94sBt;@m)"
    "1<&3SZTlMeNq-|hE(cGgDP3xbpJn0v-f69fIr<`Lt(dh>vQf~yE-On6n%`e-6?ofU3D~~pibTD3kJDPw*V)MI86u`XGk|CPnQeI)"
    "n@jm|pC&(fpB7!^lpnuei<~j~Icd{n4#TU_+l$IS_IXN_J=NDg#X#dlN$mrb=<22L{3dQT+`Q@+Z9AyxlvalQG|Cl2Paci_>wTpB"
    "FZ)T6c%{7QFP-wLU^_kOH|1yVF^l7=Z$~!{=viMXKj}}E_XMYP*C~}(54B9J4s2T{=Evn?E%l;e3P)Gper_CIEhp330dC66A7y3A"
    "YsZ)(nO(j-Svbh_xV)Up$|nx<@AlQgNu`_~z9$X`yY0K>C;hh^ujA6%5eMhD4mn&vOm#NQ652ZKZ9gx3V%n6a!P|gv>>=r`gAW&!"
    "HdSqC#MbeztJI$XAhsSpGp)<n8W2LWo&^SP7yc|~b6O-DKg-(+>$iWiv4%*ZSsOx~1594O*WdIv^Y%S|i3wo=+rShSu?<iq)%Vit"
    "F9MYpH-GM%Zp+@_b<k4#r)gCNKkcW6Qif7&17B1&r@6rV%f4&a`rKGr2gC?*)g(^oVStR3>RF&%6t<-@UzNG>tB6G)U3OES_j~i>"
    "*SOWDB5A4RZd&(+W99m~clE1-pMlz$zYN&x%sO1e=JoK8fIk1;V;$IY{r$&j)t8<FeOd+l6mREGa}HUP<@vR9^~~GEU}my^3C~?a"
    "<0*c@P|DxDZa~z;;lJF+&QJQ;`9JJyhjUEpGOcRTpZeV)tPn<8^a}n>KRkTyrc8;bo2ssC`sLy3(z<M@nxEF?!2EliO+uA7{r2##"
    "X`Q~;MC*@z__RsD(z-97*6D7I?Art_t<%^)_Ve?TzJ7kv-w(@A>vZr(-#<b~TBmQ-W2ALjRx^=pLKvQ9lU{ApshTKm-z$Vr(mMUA"
    "o+_==n(DKEyoWfg(va%<(>lGV31?|y*Uafz0vaB2^CO>1(l#+o>+rlVfzzT3{qucDT8GE#kt0Wn93nEgZGxLm55wIyyv-egCy8))"
    "{!KS^@&08ME~>5mNSsTjp}6s_`+k~G|K0aCk;83&zZS7JrN4f!6SCR3p}M8Cb}#eK05=JIM8rrQBDF|sH}K=VQ8=NrHqXk+v^Kjc"
    "#BCuEi=?%ARM-{>X|29L3Wc;*vuaA)!Xd5IqVmq0+;bt39{=31rUs|A7-|g=-aD<?Sz}&!xwK|a-Sf5}N$c(WC`>|Y(t6qII<^H%"
    "THpRrxTMX`9V2Ar_>JtQkcrGFCPoSx2)2bzeQ&oZcyeABKC#fB3ZN9P%~HI($q(Q2<xPPUrXGYxO%of~7EZCD@I`6!y6a~_weHO2"
    ")9UqA4a&iYZNU|cc~*EOe~tC109$0Og&~iASDM!h-WF=X@Mi^E2;y1c7Aa~7DO_rmMv7PPiysH(Ikkzo^+zD_3+$ZZm)L13@PGPV"
    "G)ReBt!na<_oLw(LSaHzLnZ-R1&Ro{eSaFs)oI;MuZk9;4TY=0Yu(nain#f25!EFI%s-qjzhHKz)j~BaG~S@4^{?rxLe~ghV#xM="
    "ZItGr@K4|0=CvW5)@{9N7!mWsK&mf{_r9lP*6_1~9MLokDxzH&Rt*tlt6^x*3hP{qDull+w9BsmeiYnQYfh`SK{edE+d^ejf??1#"
    "<2l9K-JDkMq5bDgImfxSlpnu`j`HoaF3+licvi?qC7RNzEUFG<Tj+<*JuCRPjwV8LTKzASxl}3XZ*@e^8UW!bPRo~;%lGAZ?ZCE;"
    "g8JVFo-_<{`4vw%ygxM%>W@2$vnfAQsXurNue5D2#4Gr)Dt|{k7vJ%|J~{%$E!GA^IN180zPPizd0!unciX6_sub_g<7fXV%wgHp"
    "nmZAv<&Pj1FW}eRjrlSh{IiCKYg(S6h_!~2!iM@gfLwc2<$b@GF!Ou<<*xGP*9S||POJC-JB|j}@BN|y_WG28rVKW~eqaCX8~rbI"
    "{_cE=J*dYtxbsUJ(b4i$Cjf8D^d9J#+5;VrcP!b1wPT4M<Q+)3x9>pLvPKWIO~d%E0SEZ@4LBO+HUk7qz`&{#FoJu4m<bplVFE^Q"
    "kKi4_Ie=>f7xNnCHOy<6*KogKZo@O+Y`6z*XlK5Nunn-F6WM~S5ZaW@>;*w=*EC(b+qG=01A05NcQ)ArUEl0laBy$mgQsOf9ngZ0"
    "=k~qM;B8yb0Ufwo7}5ja1vh(V^Wba1$9H(FHGy8|9@<%NWUY~P2G$wCKLI1S2XGJI9f1klBX~!cJ%X2c4f9~0nB&Y9qxLXSOl}IJ"
    "#WZ8;us6nuxng`%m@fu0$Ar)nL5P{%2rmYB0lse18Tkta_yDd>FzU>n!P!lX#u}b)dVo3L0420dzyNI%FoJJ@wh0)ZZ30H<8^JeD"
    "0Qg4mF|T1>!@Y*N4Rg6>-_Xch#yCr9Ok1Uy(m2yl7djfeD+;l9jWmsx2JZz$A*3i$1k-Y~x!bkOY<aTfF4y4hfe!pFclE6Wf7bxu"
    "?;Aa>yWQSLI{Wnc%bLQZZ#<<Ljg9U!t4Ei+-N4KV7@0kQdE&{DyA!xZW)94lfB_s6FoK794f7i2AyVjWP1)F5Yl^%t%Dfk}J@;ni"
    "l~V3{&b=$L6kf{Q6or<uN~zrdT(L0_1mBs0gO@Q^U@5zdWZ${c_t4QnM-LqxM%6+`2lP5aOA9SM&_Pd&LG?ffT`e>*544=2sRx+L"
    "7}q*OR}Xa1)<PTe8Rra*Eyl;X*cH+NTIgl{riEs3G0qw2b%ti}a8I-%Yv>-Kd4T2-nCy%^fB||ZV1(WYdI#v70G`DLIm5pR7@?Ip"
    "*e5cA#!&#B1N4o+0F5Is380TT%>-S{!G>91&SH>JBdf7D2e6ZYkM0N{&YS^6>>FTbPN6raAqN2By*Y>h*^KTaTJZHi2hM)tJiupg"
    "_uy{9+W{@OJ8-w)=DB^ZGx&KP`-ZpR?!nzn@D<$P!=B+CjtG3%IQ*NSe}ZqUGk|{r25?UR<Jd5K0Y-2S;2pusGu#89c?2hOv14er"
    "XyDFF&WTN#Q<IZoljhvytjv+^Mt5dd4)@IAHO1-4iOI?BETZ6)_U;7b)Sv>38?iE35CC2%#^Pj6fLoU=)2vd~*qPN$W{GGAUSn*S"
    "YgRcz?*Oe6FzU0{$Yh@ZS|?xxx9&{f9>Hr@n#G5C;IL7{q8S?12jO7LI6na4VAGR1WOK4Q_wH=vgm?Yybi*ObSu>C8$((c7vv+WH"
    "EuN*HutoL@o)$bEcv|pu0`T-L`vq6qbMDzU__&X~a0X`&fQPXOyAp1A0lh;z?j~S_-Vu67))>J*f_DJtC;;aGjT6B0*aNi6*_S{e"
    "r;l=2z-UU)kn^_yF|b#HfC7brNK*nyQ-VoT0*V4d2cB*~*5K+UU_{p7U>w%5Pw;dDdjwYxbQ3`EX$SU40Add81rIPl+XM{YoPYtk"
    "CSZWB2^hgUf^!1rI04{e4rH-MXk!ks3mHQn^BChiNjE)6Sw^CCsquic_mrwzq*55R&X%=c{0&Z{=}YQ@SF)5vUb>a12SHoX5~U+N"
    "V=0JI5A*n~d2Nprt*0_dW6Z<Ln|Ge7C_S-A(t0%LTTg?O_Hd2p0ip{U1Dic9K*D>a0Ikvoq-H5XNez?^D23>yz0%mdLahbS5=cF~"
    "MrgI5Tf!*c;Xzx&C(n3r)i*+?1!V<Q1zQ4juW-u<AqAea7K#*d6l&TMUfRC1aMD`%06VUj`xd&o60#Jk6r#Eknz|B>6pA_vMXiOI"
    "u7nqbl#cZXVHWlj?iAJ((iF-R#uT~;efn-;s8{GD|HBmn&{*8E+;EGl#AVB+!&A9-=)>j8wVPWX+?{uF=f#D~b(`BB-BoiR)mJD`"
    "2yj==dgjt`_i|}Fxxm)kUr9i4NOF&spzPfpS~9Ym-5=xd9&_5c%Pa{BJSUOC)!-@scQtKsF)a$xcEzP&`rLE3#B*{-U2#X@isXj6"
    "c98or_tVMs^l~|@je_+&-}7u=+!kxYQ+H8vO+Ds_NmmyTW^d+>smr`M?`85bq1F>6Gac-)m8n?b)Re?YNmiKN-c8GrsGXZp*DR8$"
    "T}hH6sj@`OP011_RRx`^U+Y;(E7fa@s!7G#qF$}36l<e4mhmWq>0F(=qQ+8Tsc%=**0QQ@R@1Jir)6ZVt7BKx&@wVJ2}IGliucN}"
    "I#*}Qz@(~(R3cOqk(h`AoS|(H`*$YdPLW}Badt(77CjJ`M5SjGjU@8k#9Tx=>`OvelEShDOY92Cj2n5DWGd0yJIll_OZa4Ig*9g7"
    "J7+;xw%wKO+EyFiZdbNx))`5vSS+^goPCxo8oT60oHb^-kP1Z{TtH^4fvybb)0Z18&ppmOpjo=32SLj?=iVok={C7MZb-U<sPjv^"
    "tD`T7b<y`ufd<;n2m7+1ZuaGYwkr>@G|L(xT_L7(G)7cRZhgow=tM4zPeKO(@?la!&R`h@ARj<Ze#;nVU|<PyVxC7&KuuoE9Iin<"
    "3Lt=-8sCL$U^VcNT5=6R;KP@pOArQ5p5Yp5z{@kbkI6&kD1ba@!oT5m0C16}a;-C)U_RFXd*XSXVK3}wR3QQpBq*&40wwyplIW`_"
    "P_o~YWPhjR9UzJ6R4gd@Z%WayFNH&+;$ie+fFuXMh)yZlFGYb03M&jK3fN>ThO!X|<t&DZ8QMfJWprkUxt(pqnIcAuF@0gU7^F?M"
    "lQXI>%#skqus)auO~$y%nb(faz`h8ko1B^C^6dak<nJvxdON^}5n9OMNsV+3S<o>Gpn>P`v!G|)5tvw;=lKpwU}W8iHK_^kw~z<$"
    "EMt5ZKgbeyR?N%=kab0NqZL7=`#~Dx1<}sBB6DG+;ztEhXVsb*57Q)oomFWjyk4+h2(g(3*@rOq5)jb1@DZF8#09#uN)EwJ%5p8M"
    "C4(o74fwpFQ+7)R$eE1Tvf@eEub%Cd{f_&H=w65^IxG6CAZrxGQG%UCdm?q`g`6U_GJ;*_#adGewnkB11z9^;<X1+p7ogQU%N9l}"
    "{FD(iRsfDxxGAe3B3gmh6$O-4hl2G*$=c2ptS?H|npL}Uc5ZQ1;o8oXt}lw$OYzLQW(Dkv5}L)elPO~_ONWjLFF~yUc6bRdCU`M0"
    "I@%q03Jn7^OaL73G@{R>JJ5hM*vVug%;Q?Kb%%4WnP37Ku@BE0wn@;dkX;w9%`jTwssh!D*Qpe+rO>7DWsC3*r6$3EC2kBD26l^X"
    "q39S4?2}<g;o;w;@9<BCA_FJ}(-wm<Log$QZwup*v2~*x5p@Rk2alk21or^m5xfI<sWEsQ4gdrAMgce{@D1SN9!mh=Dy`U|v|oqP"
    "VjW65)rxHICf1hhsFth>@13`BtvFYay)OlNQ;KvI+cL<~&a{q2rw)bMmOFJf)TywRr#c>H+@*_QM&5dBb2fC=XuZ=>4ZgG#htftQ"
    "g|n8SRgI-RI7C}<R7(+jgSQ}6EvoHEYPh$GQx)dm?L@WR)M_JR-Kjk{T2|cct?)0cx6xa7-Wcc<De&&ST0@<Ab&CM<_N}*-6dlw?"
    "QrjrnMdnO8Zw;B#VGhq&JIJC=>+L7Cp44_y^sxxj7Uu(#q?KqRAZ=wGn2VHmk}g_lZI^M`Zh?8DX*zhN?Tk-q!IU<}P}&w0v-_d6"
    "D2CFK7#JC?k>Tx(xuM~05Vb(8@u4P$?(V$3VI%s;IregpU~0`F%2C26@IGl7n8TD4m4jveB<G1^1y>X0_)yAl)Z0pKmD@upu^FqS"
    "xs~OEm+vawRko{KSBb9jTxGdRa+R+G`TSrFm}b#zQ3t$~wraZUN;#{>OQRB4rLUK~)^PD=jJj{Fx^61v%&C*qnqzOhG&2X^%3<%_"
    "(OVg)0O2LxSjswc;$3m#R=#;@XpX$|a&J<J*IL)k%DO0hhQUi6l{s9i<ADcaAH!S{je|-dFN64wr}7eM;=9s)9#s|As<N}j(N2|?"
    "no6qVdav$wp6*+tC{le@fqSd;Jk{TM$zaW+otFkG3%uFX_nuOE%Bb{k@Qlb(!J(vn9+2AJgOaCk7Mxm7JC$-OlZmua*^>pf&eKK<"
    "a3x)|EUTo37Mv^#QcBxdx@v(<>1gYzrv)tqxsqyH@ajCJWDK60*9Tg8dcdNDr8$G8RGqxLrBR9)mO71|F3H<lRA57lD_U5pg`EP>"
    "FnD^U^huF|d$N$$(hRJ^EoZQFM3yG&QYvEBV-~3N!=P1~qNd$s7NsCNDp<mM54Q@K7IfP=oZ4vXA#_-TYp_|EwxHa4SY{Ou&U(5V"
    "OVBMr+Gcntw}7o6Y++iV2^ti}6s~Y;qrx1_P^eRQ8wZ6oaE=Ot%!i@Ov5*(xU??F#u74=*ekd-!HW7DoSg>YeQyPv69cnP{JVaRY"
    "QK6ypq(ClKt`&P#_nLF#Nr5E{J9oLb+Hv7#ErDp=Ez1>~8^&b~#Z^HtE($#ADi&7+k?y__4up<!Rpa2UPA*RFO)kwkl5%H*yDyor"
    "H#yz(O9RwQ9Gk4>J(_8&D<U@`uq>VZ^`6uy3F$0j=h{_{F<0r%Rd-ydtR*s1e<d@mRRD%hYHtaQR9uPC*qK-*#-U_05}{=>lK>Mz"
    "+!FN|qDEyHn{<B~q!O0Za27sH12s^V6D%DH8;8QGp|EEtEDd&!J7>Q&bH#QwZg<XFix6TdWU{0*4FFdpTc)Mpk;W?NvaO+ot+oIj"
    "$Qa_!R4%6S1+=7Xqy90Avp-@F==Nyy?b1ec?0%2m<M;SIevjYd_xL@2kKg0>_&t7)-{bfAJ${eh<M;SIevjYd_xL@2kKg0>_<wW!"
    "A7956-~"
)


def get_ggml_tables_blob() -> bytes:
    blob = zlib.decompress(base64.b85decode(_B85))
    assert hashlib.sha256(blob).hexdigest() == GGML_TABLES_SHA256
    return blob


def build_rco_fp16_tables_blob() -> bytes:
    """Expand the 5 IQ grid tables (17,408 u8 -> 34,816 B exact FP16) for sm_120a RCO kernels.

    Offsets inside returned 34,816 B blob (matching ggml_tile16.h):
      u32 off    0 ( 512 u32): iq3xxs_h4[256]  (uint2)
      u32 off  512 (1024 u32): iq3s_h4[512]    (uint2)
      u32 off 1536 (1024 u32): iq2xxs_h8[256]  (uint4)
      u32 off 2560 (2048 u32): iq2xs_h8[512]   (uint4)
      u32 off 4608 (4096 u32): iq2s_h8[1024]   (uint4)
    """
    raw = np.frombuffer(get_ggml_tables_blob()[:17408], dtype=np.uint8)
    fp16 = raw.astype(np.float16)
    out = fp16.tobytes()
    assert len(out) == 34816
    return out


def get_iq_grids_f32() -> dict[str, np.ndarray]:
    """Return float32 magnitude tables for offline numpy GGML dequantization."""
    blob = get_ggml_tables_blob()
    u8 = np.frombuffer(blob[:17408], dtype=np.uint8).astype(np.float32)
    return {
        "iq3xxs": u8[0x0000:0x0400].reshape(256, 4),
        "iq3s":   u8[0x0400:0x0C00].reshape(512, 4),
        "iq2xxs": u8[0x0C00:0x1400].reshape(256, 8),
        "iq2xs":  u8[0x1400:0x2400].reshape(512, 8),
        "iq2s":   u8[0x2400:0x4400].reshape(1024, 8),
    }
