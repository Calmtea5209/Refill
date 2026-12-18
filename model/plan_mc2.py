# Exhaustive check of planned placement with marks and the reserve (one pass). own: 0 in use, 1 free, 2 in use and marked.
# Tile t: release chunk t = write own (exchange), then queue entry, then (if it was marked) reserve entry. Each needed chunk:
#   try any preferred chunk: take it if free, otherwise mark it if in use (or take it if it became free); then look at the reserve once; then take a queue ticket.
# FENCE=0 lets the queue entry become visible before the word. Every order of the single steps is explored.
import sys
def check(need, spare, nres, fence):
    T=len(need); P=T+spare
    own0=tuple([0]*T+[1]*spare); ring0=tuple(range(T,P)); res0=tuple(range(T,T+nres))
    init=(tuple((0,need[t],-1,0) for t in range(T)), own0, ring0, 0, res0, 0, 0)       # tiles(pc,left,ticket,flag), own, ring, head, reserve, rhead, started
    seen={init}; st=[init]; owners_ok=True
    while st:
        tiles,own,ring,head,res,rh,started=st.pop(); nxt=[]
        if all(x[0]==9 for x in tiles): continue
        for t,(pc,left,tk,fl) in enumerate(tiles):
            def go(x,o=own,r=ring,h=head,v=res,q=rh,s=started): nxt.append((tiles[:t]+(x,)+tiles[t+1:],o,r,h,v,q,s))
            def put(i,x): return own[:i]+(x,)+own[i+1:]
            def got(): return (4 if left>1 else 9,left-1,-1,0)
            if pc==0:
                if started==t: go((1,left,-1,0),s=started+1)
            elif pc==1:                                                    # exchange own -> 1; remember whether it was marked
                m=1 if own[t]==2 else 0
                go((2,left,-1,m),o=put(t,1))
                if not fence: go((6,left,-1,m),r=ring+(t,))                  # without the fence the entry may be seen first (the exchange follows)
            elif pc==2: go((3 if fl else 4,left,-1,0),r=ring+(t,))
            elif pc==3: go((4,left,-1,0),v=res+(t,))                         # marked chunk joins the reserve
            elif pc==6: go((3 if own[t]==2 else 4,left,-1,0),o=put(t,1))
            elif pc==4:
                if left==0: go((9,0,-1,0)); continue
                for c in range(P):
                    if own[c]==1: go(got(),o=put(c,0))
                    elif own[c]==0: go((5,left,-1,0),o=put(c,2))             # mark
                    else: go((5,left,-1,0))
            elif pc==5:                                                    # reserve, non-blocking
                if rh<len(res):
                    c=res[rh]
                    if own[c]==1: go(got(),o=put(c,0),q=rh+1)
                    else: go((5,left,-1,0),q=rh+1)                         # stale reserve entry
                else: go((7,left,head,0),h=head+1)
            elif pc==7:
                if tk<len(ring):
                    c=ring[tk]
                    if own[c]==1: go(got(),o=put(c,0))
                    else: go((5 if False else 8,left,-1,0))                  # stale queue entry: take the next ticket
            elif pc==8: go((7,left,head,0),h=head+1)
        if not nxt: return False
        for n in nxt:
            if n not in seen: seen.add(n); st.append(n)
            if len(seen)>4000000: return None
    return len(seen)
for need in [(2,1,1),(1,2,0),(3,0,1),(2,1,0),(1,1,1)]:
    used=0; sig=0
    for t,x in enumerate(need): used+=x; sig=max(sig,used-(t+1))
    sig=max(sig,0)
    for nres in (0,1):
        for fence in (1,0):
            r=check(need,sig,min(nres,sig),fence); print('needs',need,'sigma',sig,'reserve',min(nres,sig),'fence' if fence else 'no fence','->','finishes in every order (%d states)'%r if r else ('CAN STOP' if r is False else 'too many states'),flush=True)
