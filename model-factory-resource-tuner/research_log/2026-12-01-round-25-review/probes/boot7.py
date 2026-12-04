import numpy as np
rng=np.random.default_rng(1)
n=np.array([1160,1163,900,900,764,764,765],float)  # unseen Job pods per family, approx (mem 2323, cpu 1800, gpu 2293)
def poisson_ci(mu, B=2000):
    W=rng.poisson(1.0,(B,7)); est=(W@(n*mu))/np.maximum(W@n,1e-9)
    return np.quantile(est,[0.025,0.975]), np.mean(W.sum(1)==0)
def t_ci(mu):
    from scipy import stats
    m=np.mean(mu); se=np.std(mu,ddof=1)/np.sqrt(7); q=stats.t.ppf(0.975,6); return m-q*se, m+q*se
for sigma in (0.5,1.0):
    cov=covt=0; zero=0; N=1000
    true=np.exp(np.log(0.4)+sigma**2/2)
    for _ in range(N):
        mu=np.exp(np.log(0.4)+sigma*rng.standard_normal(7))
        (lo,hi),z=poisson_ci(mu); cov+=lo<=true<=hi; zero+=z
        lo,hi=t_ci(mu); covt+=lo<=true<=hi
    print(f"family heterogeneity sigma={sigma}: Poisson cluster bootstrap 95% CI covers {cov/N:.1%}; t(6) on family means covers {covt/N:.1%}; share of replicates with all-zero weights {zero/N:.4f}")
# paired differences: a contrast that is mostly one family
d=np.array([0,0,0,0,0,0,-3.0])  # one family carries the effect
(lo,hi),_=poisson_ci(d); print("one-family effect, Poisson CI:", lo.round(2), hi.round(2), "point", (n@d/n.sum()).round(3))
