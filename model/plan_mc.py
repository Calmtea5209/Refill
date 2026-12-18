# Exhaustive check of the planned-placement ownership protocol (one pass, whole tiles as steps of small size).
# Tile t: release input chunk t (two writes: own word, queue entry), then take need[t] chunks: try any ONE preferred chunk directly, else take a queue ticket.
# FENCE=1: the own word is visible before the entry. FENCE=0: the two writes may become visible in either order, and a pop may discard an entry whose word it still sees as 0.
import sys, itertools
def check(need, spare, fence):
    T=len(need); P=T+spare
    # state: pc per tile, remaining needs, own word (global), ring entries, head, held tickets, pending visibility writes
    init=(tuple((0,need[t],-1) for t in range(T)), tuple([0]*T+[1]*spare), tuple(range(T,P)), 0, 0)   # (pc, left, ticket), own, ring, head, started
    seen={init}; st=[init]; taken_twice=False
    while st:
        tiles,own,ring,head,started=st.pop(); nxt=[]; done=all(x[0]==9 for x in tiles)
        if done: continue
        for t,(pc,left,tk) in enumerate(tiles):
            def upd(npc,nleft,ntk,o=own,r=ring,h=head,s=started): nxt.append((tiles[:t]+((npc,nleft,ntk),)+tiles[t+1:],o,r,h,s))
            if pc==0:                                   # take a ticket in order
                if started==t: upd(1,left,-1,s=started+1)
            elif pc==1:                                 # release: own word, then entry (or, without the fence, entry first)
                upd(2,left,-1,o=own[:t]+(1,)+own[t+1:])
                if not fence: upd(3,left,-1,r=ring+(t,))
            elif pc==2: upd(4,left,-1,r=ring+(t,))
            elif pc==3: upd(4,left,-1,o=own[:t]+(1,)+own[t+1:])
            elif pc==4:
                if left==0: upd(9,0,-1); continue
                for c in range(P):                      # direct attempt on one preferred chunk
                    if own[c]==1: upd(4 if left>1 else 9,left-1,-1,o=own[:c]+(0,)+own[c+1:])
                upd(5,left,head,h=head+1)               # or go to the queue
            elif pc==5:
                if tk<len(ring):
                    c=ring[tk]
                    if own[c]==1: upd(4 if left>1 else 9,left-1,-1,o=own[:c]+(0,)+own[c+1:])
                    else: upd(4,left,-1)                # stale entry: skipped
        if not nxt: return False
        for n in nxt:
            if n not in seen: seen.add(n); st.append(n)
    return len(seen)
for need in [(2,1,1),(2,0,1,1),(1,2,0,1),(2,1,0,1),(3,0,1)]:
    used=0; sig=0
    for t,x in enumerate(need): used+=x; sig=max(sig,used-(t+1))
    for fence in (1,0):
        r=check(need,max(sig,0),fence); print('needs',need,'sigma',sig,'fence' if fence else 'no fence','->','finishes in every order (%d states)'%r if r else 'CAN STOP')
    r=check(need,max(sig,0)-1,1) if sig>0 else None
    if sig>0: print('   one chunk less, with fence ->','finishes' if r else 'can stop')
