"""Causal tabletop estimates. No scene, simulator or controller dependencies."""
from dataclasses import dataclass, field

import numpy as np



def _visible_span_candidate(stereo, anchors, crossing=None):
    """Bound a connected interior arc directly from one calibrated stereo segment.

    In the fitted curve 'observed' can also mean an anchor interpolation.
    Select by continuous measured support before checking the registered length.
    No regressed material station may grant additional reach.
    """
    if stereo is None:
        return None
    xyz, ids = stereo
    delta = anchors[1]-anchors[0]
    chord = float(np.linalg.norm(delta))
    if len(xyz)<4 or chord<.045:
        return None
    advance=(xyz-anchors[0])@delta/chord
    if advance[-1]<advance[0]:
        xyz,ids,advance = xyz[::-1],ids[::-1],advance[::-1]
    valid = (advance>.012)&(advance<chord-.012)&np.isfinite(xyz).all(axis=1)
    edges = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    linked = (valid[1:]&valid[:-1]&(ids[1:]==ids[:-1])&(edges<=.030)
              &(np.diff(advance)>-.001))
    transitions = np.diff(np.r_[False,linked,False].astype(np.int8))
    start, end = np.flatnonzero(transitions>0),np.flatnonzero(transitions<0)
    if not len(start):
        return None
    # The longest component may be a hanging tail nearly parallel to the span.
    # Select only the contiguous run containing the independently paired crossing.
    if crossing is not None:
        dist = np.linalg.norm(xyz-np.asarray(crossing), axis=1)
        near = np.array([dist[i:j+1].min() <= .022 for i,j in zip(start,end)])
        if near.sum() != 1:
            # A unique incompatible branch can still diagnose excess arc.
            if len(start) == 1:
                a,b = start[0],end[0]
                bound = np.linalg.norm(xyz[a]-anchors[0])+edges[a:b].sum()+np.linalg.norm(xyz[b]-anchors[1])
                return dict(rejected='wrong_branch', excluded_arc_m=float(bound))
            return dict(rejected='wrong_branch')
        start,end = start[near],end[near]
    support = advance[end]-advance[start]
    j = int(np.argmax(support))
    a,b = start[j],end[j]
    if b-a<3 or support[j]<.040:
        return None
    left = float(np.linalg.norm(xyz[a]-anchors[0]))
    right = float(np.linalg.norm(xyz[b]-anchors[1]))
    middle=float(edges[a:b].sum())
    return dict(left_m=left, right_m=right, middle_m=middle, points=int(1+b-a))


@dataclass
class ContactStationEstimator:
    """Independent endpoint/CoP evidence. No FK path is inverted to obtain material."""
    tick: int = -1
    track: list = field(default_factory=list)
    last_slip: float | None = None
    tight: bool = False
    report: dict = field(default_factory=dict)
    committed: bool = False

    ownership_epoch: int = -1
    validated_at: int = -100

    def revoke(self,ledger,reason):
        if self.ownership_epoch>=0:
            ledger.material.independent_owner=False
            ledger.material.votes=0
            ledger.material.confidence='ambiguous'
            ledger.material.mark_conflict(str(reason))
            ledger.station_ambiguous=True
            self.committed=False
            self.ownership_epoch=-1
            self.reject(reason)

    @classmethod
    def dual_optical(cls,x,ids,end,tip,tail,prior,loaded,loads,length):
        """Integrate two observed, terminated branches separately. Never bridge a gap."""
        if (x is None or ids is None or tip is None or prior is None or len(x)<5 or
                len(x)!=len(ids) or not np.isfinite(x).all()):
            return None,'missing_arc'
        x=np.asarray(x,float)
        ids=np.asarray(ids)
        runs=np.split(x,np.flatnonzero(ids[1:]!=ids[:-1])+1)
        # A distant end has no right-end voting power. Only a measured
        # endpoint on a connected suffix can contribute to its length.
        near=[r for r in runs if len(r)>=5 and
              min(np.linalg.norm(r[j]-tip) for j in (0,-1))<=.004]
        if len(near)>1:
            return None,'right_branch_conflict'
        r=near[0] if near else tail
        if r is None or len(r)<5:
            return None,'missing_distal_suffix'
        if np.linalg.norm(r[0]-tip)<np.linalg.norm(r[-1]-tip):
            r=r[::-1]
        hit=cls.distal_surface(r,np.zeros(len(r)),tip,loaded[1],loads[1])
        if hit is None:
            return None,'distal_surface_gap'
        if end is None or np.linalg.norm(end-tip)<.020:
            return None,'no_independent_left_endpoint'
        ends=[run for run in runs if len(run)>=5 and
              min(np.linalg.norm(run[j]-end) for j in (0,-1))<=.004]
        if len(ends)!=1 or (near and ends[0] is near[0]):
            return None,'left_branch_conflict'
        left=ends[0]
        middle=[p for p in runs if p is not left and not (near and p is near[0]) and len(p)>=5]
        if not middle:
            return None,'no_visible_slack'
        if np.linalg.norm(left[-1]-end)<np.linalg.norm(left[0]-end):
            left=left[::-1]
        pieces=[left,*middle,r]
        labels=np.repeat(np.arange(len(pieces)),[len(p) for p in pieces])
        pts=np.concatenate(pieces)
        matches=[]
        for pad,force in zip(loaded[0],loads[0]):
            if not np.isfinite(force) or force<.08:
                continue
            surfaces=np.stack([pad,hit[3]])
            obs=cls.optical(pts,labels,tip,surfaces,length,partial=True)
            if obs is None or abs(length-obs[0][1]-hit[0])>.003:
                continue
            if abs(obs[0][0]-prior)>.075 or np.linalg.norm(obs[1][1]-hit[1])>.003:
                continue
            matches.append((float(force),obs,surfaces,hit))
        if not matches or np.ptp([m[1][0][0] for m in matches])>.003:
            return None,'left_contact_nonunique_or_gap'
        return max(matches,key=lambda m:m[0])[1:],'independent_tails'

    def reject(self, why):
        self.track.clear()
        self.report.update(reason=why, votes=0)
        return None

    @staticmethod
    def local_pull(net, axes, weight, points, labels, crossing, *, radius=None, hulls=None):
        """Local force bound only. Independent of tail registration and span votes.

        Estimate inward directions on one continuous stereo leg pair. Bound
        all gravitational load shares, and include contact-to-proxy angular
        spread and disagreement between optical and FK directions. Neither
        this value nor a local contact interval is a material length.
        """
        if any(x is None for x in (net,axes,weight,points,labels,crossing)):
            return None
        f=np.asarray(net,float)
        axes=np.asarray(axes,float)
        x=np.asarray(points,float)
        if (f.shape!=(2,3) or axes.shape!=(2,3) or x.shape!=(len(labels),3)
                or weight<=0 or not np.isfinite(weight) or not np.isfinite([f,axes]).all()
                or not np.isfinite(x).all() or not np.isfinite(crossing).all()):
            return None
        runs=np.split(x,np.flatnonzero(np.diff(labels))+1)
        arcs=[p for p in runs if len(p)>=8 and np.min(np.linalg.norm(p-crossing,axis=1))<=.015
              and p[:,1].min()<crossing[1]-.010 and p[:,1].max()>crossing[1]+.010]
        if len(arcs)!=1:
            return None
        a=arcs[0]
        if a[0,1]>a[-1,1]:
            a=a[::-1]
        delta=np.diff(a,axis=0)
        if np.min(delta[:,1])<=0 or np.max(np.linalg.norm(delta,axis=1))>.025:
            return None
        # The peg fixes topology, not either contact tangent. Only use
        # monotone, isolated pieces between that plane and the appropriate
        # loaded hand. Never fit a secant across two segmentation labels.
        sides=[a,a[::-1]]
        hands=np.asarray(crossing)-axes
        if hulls is not None and hands[0,1]<crossing[1]<hands[1,1]:
            for k,sign in enumerate((-1.,1.)):
                edge=sign*(sides[k][0,1]-crossing[1])
                stop=sign*(hands[k,1]-crossing[1])
                nearby=[]
                for piece in runs:
                    if len(piece)<5:
                        continue
                    depth=sign*(piece[:,1]-crossing[1])
                    if depth.min()<=edge or depth.max()>stop:
                        continue
                    ordered=piece if depth[0]>depth[-1] else piece[::-1]
                    diff=np.diff(ordered,axis=0)
                    if (np.max(diff[:,1]*sign)>=0. or np.max(np.linalg.norm(diff,axis=1))>.025
                            or np.linalg.norm(ordered[0]-hands[k])>=np.linalg.norm(sides[k][0]-hands[k])):
                        continue
                    nearby.append(ordered)
                if len(nearby)>1:
                    return None
                if nearby:
                    sides[k]=nearby[0]
        fit=np.array([-2.,-1.,0.,1.,2.])@np.stack([p[:5] for p in sides])
        length=np.linalg.norm(axes,axis=1)
        fit_length=np.linalg.norm(fit,axis=1)
        if min(length)<.05 or min(fit_length)<.005:
            return None
        direction=axes/length[:,None]
        disagreement=np.arccos(np.clip(np.sum(fit*direction,axis=1)/fit_length,-1.,1.))
        # Outside the validated local envelope return unknown, never zero.
        if np.max(disagreement)>np.deg2rad(18.):
            return None
        radius=np.broadcast_to(np.asarray(.0 if radius is None else radius,float),(2,))
        if not np.isfinite(radius).all() or np.any(radius<0.) or np.any(radius>=length):
            return None
        cone=np.maximum(np.deg2rad(30.),np.arcsin(radius/length))+disagreement
        optical_cone=cone.copy()
        surface_rays=[]
        if hulls is not None:
            # For half angles below pi/2 the cone is convex. Including
            # the extreme vertices encloses every face and every CoP.
            for k,h in enumerate(hulls):
                rays=crossing-h
                depth=rays@direction[k]
                if not len(h) or depth.min()<=.005 or not np.isfinite(rays).all():
                    return None
                spread=np.arccos(np.clip(np.min(depth/np.linalg.norm(rays,axis=1)),-1.,1.))
                cone[k]=max(cone[k],spread+disagreement[k])
                surface_rays.append((rays,depth))
        if np.max(cone)>np.deg2rad(80. if hulls is not None else 60.):
            return None
        # A convex support function attains its largest value at a
        # gravity-share endpoint. Include both, including a completely
        # unloaded leg. The two hand estimates are never averaged.
        v=f[None,:,:]-np.array([0.,weight])[:,None,None]*np.array([0.,0.,1.])
        size=np.linalg.norm(v,axis=2)
        phi=np.arccos(np.clip(-np.sum(v*direction,axis=2)/np.maximum(size,1.e-12),-1.,1.))
        pull=np.maximum(0.,np.cos(np.maximum(0.,phi-optical_cone))*size)
        # Union of the optical cone and the actual FK surface-ray cone.
        # A circular enclosure of an eccentric palm also invents support
        # on the opposite side. Bound the force functional directly.
        for k,(rays,depth) in enumerate(surface_rays):
            projection=-rays@v[:,k].T
            # For a positive numerator the denominator is at least the
            # ray's axial projection. For a negative numerator use the
            # triangle inequality. These bounds extend to every convex
            # combination by taking the largest vertex ratio.
            lengths=np.linalg.norm(rays,axis=1)
            maximum=np.max(projection/np.where(projection>0.,depth[:,None],lengths[:,None]),axis=0)
            separation=np.arccos(np.clip(maximum/np.maximum(size[:,k],1.e-12),-1.,1.))
            worst=size[:,k]*np.cos(np.maximum(0.,separation-disagreement[k]))
            pull[:,k]=np.maximum(pull[:,k],worst)
        imbalance=np.linalg.norm(f.sum(axis=0)-[0.,0.,weight])
        error=.020+float(imbalance)
        return dict(pull_upper_n=float(pull.max()+error),cone_rad=cone.tolist(),optical_cone_rad=optical_cone.tolist(),
                    model_error_n=error,axis=direction.tolist(),surface_bound=bool(hulls is not None or np.all(radius>0.)))

    @staticmethod
    def wrench(net, axes, *, gravity=None, angle=None, error=None):
        """Upper bound on outward pull. Both local axes point into the span."""
        if gravity is None or angle is None or error is None:
            return None
        if net is None or axes is None:
            return None
        force, directions = np.asarray(net, float), np.asarray(axes, float)
        if force.shape != (2,3) or directions.shape != (2,3):
            return None
        lengths = np.linalg.norm(directions, axis=1)
        if not np.isfinite([force,directions]).all() or min(lengths) < .001:
            return None
        angle = np.broadcast_to(np.asarray(angle,float), (2,))
        error = np.broadcast_to(np.asarray(error,float), (2,))
        if (not np.isfinite(np.r_[angle,error]).all() or min(error)<0 or min(angle)<0
                or max(angle)>np.deg2rad(5.) or not np.isfinite(gravity).all()):
            return None
        force = force - np.asarray(gravity,float)
        axial = -np.einsum('ij,ij->i', force, directions)/lengths
        return float(np.max(np.maximum(0.,axial) + 2*np.sin(angle/2)*
                            np.linalg.norm(force,axis=1) + .020 + error))

    @staticmethod
    def distal_surface(points, ids, tip, surfaces, loads):
        """Project loaded pad surfaces onto the connected tip-side suffix only."""
        if points is None or tip is None or ids is None:
            return None
        x, ids = np.asarray(points,float), np.asarray(ids)
        if len(x)<5 or len(ids)!=len(x) or not np.isfinite(x).all():
            return None
        if np.linalg.norm(x[-1]-tip)<np.linalg.norm(x[0]-tip):
            x,ids=x[::-1],ids[::-1]
        if np.linalg.norm(x[0]-tip)>.004:
            return None
        cuts=np.flatnonzero(ids!=ids[0])
        x=x[:int(cuts[0])] if len(cuts) else x
        if len(x)<5:
            return None
        v=np.diff(x,axis=0)
        ds=np.linalg.norm(v,axis=1)
        arc=np.r_[0.,ds.cumsum()]
        hits=[]
        for pad,load in zip(surfaces,loads):
            if load<.08 or not np.isfinite(load):
                continue
            u=np.clip(np.einsum('ij,ij->i',pad-x[:-1],v)/np.maximum(ds**2,1.e-16),0.,1.)
            p=x[:-1]+u[:,None]*v
            gap=np.linalg.norm(p-pad,axis=1)
            near=np.flatnonzero(gap<=.006)
            if not len(near):
                continue
            if np.ptp((arc[:-1]+u*ds)[near])>.018:
                return None
            j=int(near[gap[near].argmin()])
            if (min(ds[:j+1])<1.e-6 or max(ds[:j+1])>.018 or j<2 or
                    np.min((v[:j]*v[1:j+1]).sum(axis=1))<0):
                return None
            hits.append((float(arc[j]+u[j]*ds[j]),p[j],-v[j]/ds[j],pad))
        if not hits:
            return None
        hit=min(hits,key=lambda h:h[0])
        return hit if .058<=hit[0]<=.132 else None

    @staticmethod
    def optical(points, ids, tip, pads, length, *, partial=False):
        """Locate each contact from its own contiguous optically terminated tail."""
        if points is None or tip is None or ids is None:
            return None
        x = np.asarray(points, float)
        ids = np.asarray(ids)
        if len(x)<8 or len(ids)!=len(x) or not np.isfinite(x).all():
            return None
        if np.linalg.norm(x[0]-tip)<np.linalg.norm(x[-1]-tip):
            x, ids = x[::-1], ids[::-1]
        if np.linalg.norm(x[-1]-tip)>.004:
            return None
        # A clipped end, repeated station or unobserved gap is not material.
        v = np.diff(x,axis=0)
        d = np.linalg.norm(v,axis=1)
        if partial and np.any(ids!=ids[0]):
            # Neither the inter-hand chord nor the missing inner arc contributes
            # to the endpoint integrals. Require both actual CoPs on visible
            # tail segments, plus independently visible slack on the interior.
            cuts=np.flatnonzero(ids[1:]!=ids[:-1])+1
            if len(cuts)<2 or cuts[0]<5 or len(x)-cuts[-1]<4:
                return None
            slack=0.
            for run in np.split(x,cuts)[1:-1]:
                if len(run)<5:
                    continue
                dv=np.diff(run,axis=0)
                ds=np.linalg.norm(dv,axis=1)
                if min(ds)<1.e-6 or max(ds)>.025 or np.min((dv[1:]*dv[:-1]).sum(axis=1))<0:
                    continue
                # Coarsen for a one-sided visual sag witness, never a station.
                sparse=run[np.unique(np.r_[np.arange(0,len(run),4),len(run)-1])]
                slack=max(slack,float(np.linalg.norm(np.diff(sparse,axis=0),axis=1).sum()
                                      -np.linalg.norm(run[-1]-run[0])-.002*len(sparse)))
            ss=[]; piv=[]; axes=[]
            for tail,pad in zip((x[:cuts[0]],x[cuts[-1]:][::-1]),pads):
                dv=np.diff(tail,axis=0)
                ds=np.linalg.norm(dv,axis=1)
                if (not np.isfinite(tail).all() or min(ds)<1.e-6 or max(ds)>.025 or
                        np.min((dv[1:]*dv[:-1]).sum(axis=1))<0):
                    return None
                u=np.clip(((pad-tail[:-1])*dv).sum(axis=1)/ds**2,0.,1.)
                pts=tail[:-1]+dv*u[:,None]
                gaps=np.linalg.norm(pts-pad,axis=1)
                j=int(gaps.argmin())
                arc=np.r_[0.,np.cumsum(ds)][:-1]+ds*u
                if gaps[j]>.006 or arc[j]<.010 or np.any((gaps<=.006)&(abs(arc-arc[j])>.018)):
                    return None
                ss.append(arc[j]);piv.append(pts[j]);axes.append(dv[j])
            if length-sum(ss)<.030 or ss[0]<=ss[1]:
                return None
            return (np.array([ss[0],length-ss[1]]),np.stack(piv),np.stack(axes),.006,slack)
        if np.any(ids!=ids[0]) or min(d)<1.e-6 or max(d)>.018:
            return None
        if np.any(np.sum(v[1:]*v[:-1],axis=1)<0.):
            return None
        arc = np.r_[0., np.cumsum(d)]
        if abs(arc[-1]-length)>.008:
            return None
        r = pads[:,None,:]-x[None,:-1,:]
        u = np.clip(np.einsum('ijk,jk->ij',r,v)/(d*d),0.,1.)
        dist = np.linalg.norm(r-u[:,:,None]*v,axis=2)
        j = np.argmin(dist,axis=1)
        if j[0]>=j[1] or np.max(dist[np.arange(2),j])>.006:
            return None
        station = arc[j]+d[j]*u[np.arange(2),j]
        if np.any((dist<=.006)&(abs(arc[:-1]+d*u-station[:,None])>.018)):
            return None
        # Measure each station from its own free end, without stretching a fit.
        station[1] += length-arc[-1]
        if station[0]<.010 or station[1]>length-.010 or np.diff(station)[0]<.030:
            return None
        pivots = x[j]+v[j]*u[np.arange(2),j,None]
        return station, pivots, v[j]*np.array([[1.],[-1.]]), float(abs(arc[-1]-length))

    def observe(self, tick, *, optical, net, pads, slip, prior, supported, taut, conflict,
                crossing=None, axes=None, calibration=None):
        if tick<=self.tick:
            return None
        if self.tick+1!=tick:
            self.track.clear()
            self.last_slip=None
        self.tick=tick
        pull=self.wrench(net,axes if optical is None else optical[2],**(calibration or {}))
        self.report=dict(tick=tick, pull_upper_n=pull, votes=0, committed=self.committed)
        previous,self.last_slip=self.last_slip,slip
        if pull is None or pull>=.40 or taut:
            self.tight=True
        elif pull<=.30:
            self.tight=False
        if optical is None or pull is None or not supported or conflict:
            return self.reject('incomplete_or_conflicting')
        s,pivots,_,closure=optical[:4]
        if (not np.isfinite([*s,*prior,slip,closure]).all() or
                not np.isfinite([pads,pivots]).all() or slip<0 or slip>=.0065
                or previous is None or slip>previous+1.e-9):
            return self.reject('slip_or_gap')
        if self.track:
            last=self.track[-1]
            if np.max(np.linalg.norm((pivots-last[1])-(pads-last[2]),axis=1))>.003:
                return self.reject('fk_disagreement')
        # Systematic uncertainty is not reduced by stationary repetitions.
        error=.003+closure+float(np.linalg.norm(pivots-pads,axis=1).max())
        path=(float(np.linalg.norm(pivots[1]-pivots[0])) if crossing is None
              else float(np.linalg.norm(pivots-np.asarray(crossing),axis=1).sum()))
        slack=float(s[1]-s[0]-2*error-path)
        if len(optical)==5:
            slack=min(slack,optical[4])
        upward=bool(s[1]-s[0]>prior[1]-prior[0]+1.e-10)
        self.report.update(stations_m=s.tolist(), slack_lower_m=slack, upward=upward, tight=self.tight)
        if not np.isfinite([path,slack]).all() or slack<0. or taut:
            return self.reject('taut_or_inconsistent')
        if (upward or getattr(self,'require_dual',False)) and (self.tight or pull>.30 or slack<.005):
            return self.reject('expansion_locked')
        self.track=(self.track+[(s.copy(),pivots.copy(),pads.copy(),error,upward,slack,pull)])[-4:]
        self.report.update(votes=len(self.track), reason='collecting')
        if len(self.track)<4 or self.committed:
            return None
        samples=np.stack([a[0] for a in self.track])
        if np.ptp(samples,axis=0).max()>.003:
            return self.reject('station_jump')
        bound=max(a[3] for a in self.track)
        lo,hi=samples.min(axis=0)-bound,samples.max(axis=0)+bound
        mid=samples.mean(axis=0)
        safe=float(lo[1]-hi[0])
        if safe<path or ((getattr(self,'require_dual',False) or mid[1]-mid[0]>prior[1]-prior[0]) and
                         (safe-path<.005 or any(a[5]<.005 or a[6]>.30 for a in self.track))):
            return self.reject('interval_taut')
        self.report.update(reason='independent', safe_m=safe, interval_m=np.stack([lo,hi]).T.tolist())
        return mid,pivots,(float(lo[0]),float(hi[0])),(float(lo[1]),float(hi[1]))


@dataclass
class SendBudget:
    fine: bool = False
    coarse_used: int = 0
    fine_used: int = 0
    coarse_attempts: int = 0
    fine_attempts: int = 0
    tick: int = -1

    def enter(self, recovery):
        if not self.fine:
            self.coarse_attempts = recovery.total_attempts
            self.fine = True
            recovery.total_attempts = self.fine_attempts
            recovery.attempts = 0
            recovery.search_windows = 0
            recovery.tried.clear()
        recovery.fine_limits = True

    @property
    def remaining(self):
        return 24-self.fine_used if self.fine else 40-self.coarse_used

    def debit(self,tick,eligible,delta):
        if tick<=self.tick or not eligible or not np.any(np.abs(delta)>1.e-8):
            return False
        if self.remaining<=0:
            raise ValueError('L1 action beyond phase limit')
        self.tick=tick
        if self.fine:
            self.fine_used+=1
        else:
            self.coarse_used+=1
        return True


@dataclass
class RecoveryWatermark:
    best: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    stamps: dict = field(default_factory=dict)
    credits: int = 0

    def advance(self, tick, distance=None, margin=None):
        earned=False
        for k,v,unit in (('grip',distance,.001),('margin',margin,.0005)):
            if self.stamps.get(k)==tick:
                continue
            if v is None or not np.isfinite(v) or self.stamps.get(k,-1)!=tick-1:
                self.samples[k]=[]
            self.stamps[k]=tick
            if v is None or not np.isfinite(v):
                continue
            x=float(-v if k=='grip' else v)
            if k not in self.best:
                self.best[k]=x
                continue
            series=self.samples[k]=(self.samples.get(k,[])+[x])[-3:]
            if len(series)==3 and min(series)>=self.best[k]+unit-1.e-12:
                self.best[k]=max(series)
                series.clear()
                earned=True
        self.credits+=int(earned)
        return earned


@dataclass
class MaterialState:
    registered_s: float | None = None
    observed_s: float | None = None
    filtered_s: float | None = None
    planning_s: float | None = None
    station_interval: tuple | None = None
    anchor_epoch: int = 0
    confidence: str = 'unknown'
    right_s: float | None = None
    path_m: float | None = None
    contradiction: bool = False
    votes: int = 0
    reasons: tuple = ()
    _previous: float | None = None
    geometry_reasons: tuple = ()
    rejection_set: tuple = ()
    candidate: dict = field(default_factory=dict)

    independent_owner: bool = False
    independent_interval: tuple | None = None
    independent_right: tuple | None = None
    conflict_source: str | None = None
    conflict_tick: int = -1
    clearance: tuple | None = None

    @property
    def live_conflict(self):
        # A legacy censored search is absence of evidence. Never infer
        # clearance from its age, or discard an identified contradiction.
        return self.contradiction and not (self.path_m is None and
            self.reasons in (('search_boundary_hit',), ('censored_fragment',)) and
            self.conflict_source in (None,'search_boundary_hit'))

    def mark_conflict(self, source):
        self.contradiction = True
        self.conflict_source = source
        self.conflict_tick = getattr(self,'sample_tick',-1)
        self.conflict_epoch = self.anchor_epoch
        self.clearance = None

    def confirm_path(self, tick, epoch, path, *, independent):
        if (not independent or epoch!=self.anchor_epoch or self.conflict_source!='search_boundary_hit'
                or tick<=self.conflict_tick or self.conflict_epoch!=epoch or path is None
                or not 0.<path<=self.lower_span):
            return False
        self.clearance = (tick,epoch,float(path),self.lower_span)
        self.contradiction = False
        self.conflict_source = None
        return True

    def register(self, left, right):
        self.__init__(registered_s=float(left), filtered_s=float(left), right_s=float(right),
                      station_interval=(left-.008, left+.008), anchor_epoch=self.anchor_epoch+1,
                      confidence='registered')

    @staticmethod
    def overhang(total, right):
        return max(0., float(total-right))

    @property
    def lower_span(self):
        if self.station_interval is None or self.right_s is None:
            return 0.
        right = self.independent_right[0] if self.independent_right else self.right_s
        return max(0., right-max(self.station_interval[1], self.registered_s))

    def motion_tier(self, slip):
        """Local feasibility never changes registration or authorizes feed."""
        if (not np.isfinite(slip) or not 0. <= slip < .008 or self.station_interval is None
                or self.registered_s is None or self.right_s is None
                or not np.isfinite((*self.station_interval, self.right_s, self.registered_s)).all()
                or self.station_interval[0] > self.station_interval[1] or self.lower_span <= .020):
            return 'INVALID'
        if self.confidence == 'observed' and self.votes >= 4 and not self.contradiction:
            return 'ABSOLUTE'
        return 'LOCAL_CONSERVATIVE'

    def reject_boundary(self, station, gap):
        # A nearest point at a search cap is a censored sample, not a vote.
        if (self.contradiction and self.conflict_source is None and self.path_m is None
                and not self.geometry_reasons and self.reasons==('search_boundary_hit',)):
            self.mark_conflict('search_boundary_hit')
        self.reasons = self.rejection_set = ('search_boundary_hit',)
        self.geometry_reasons = ()
        self.confidence, self.votes, self._previous = 'ambiguous', 0, None
        self.candidate = dict(search_boundary_hit=True, rejected_s=float(station),
                              gap_m=float(gap) if np.isfinite(gap) else None)
        self.observed_s = self.path_m = None
        self.station_interval = (min(self.registered_s, self.filtered_s)-.008,
                                 max(self.registered_s, self.filtered_s)+.008)
        return self.filtered_s

    def associate(self, nodes, grid, anchors, station, gap, *, visible, crossing, right,
                  supported, absolute, terminal=None, stereo=None):
        """Build a single candidate after local projection. Never mix two associations.

        A straight chord through the observed interior is a lower bound for a hidden
        interval. Its modelled slack may diagnose occlusion, never grant extra feed.
        """
        length = self.right_s-self.registered_s
        anchors = np.asarray(anchors, float)
        if not np.isfinite(station+gap) or not np.isfinite(anchors).all() or not station < right:
            self.reasons, self.geometry_reasons = ('continuous','geometry'), ('missing_projection',)
            self.votes, self.confidence, self._previous = 0, 'ambiguous', None
            self.candidate = {}
            self.station_interval = (min(self.registered_s,self.filtered_s)-.008,
                                     max(self.registered_s,self.filtered_s)+.008)
            self.rejection_set = ('missing_observation',)
            self.observed_s = self.path_m = None
            return self.filtered_s
        chord = float(np.linalg.norm(anchors[1]-anchors[0]))
        # Do not splice the modelled grip roots into the measured FK chord.
        # Suppress partial nodes under the contact pads at both ends.
        keep = (grid > station+.012) & (grid < right-.012)
        visible = np.asarray(visible, bool) if visible is not None else np.zeros(len(grid),bool)
        valid = keep & visible & np.isfinite(nodes).all(axis=1)
        # Only the first continuous observed fragment supports a left station.
        # Summing across disconnected branches folds the same optical path
        # into the span twice. Hidden intervals retain their registered bounds.
        visible_ids = np.flatnonzero(valid)
        if visible_ids.size:
            lengths = np.linalg.norm(np.diff(nodes[visible_ids],axis=0),axis=1)
            breaks = np.flatnonzero((np.diff(visible_ids)>1) | (lengths>.018) |
                                    (np.diff(grid[visible_ids])>.018))
            valid[:] = False
            for frag in np.split(visible_ids,breaks+1):
                if len(frag)>=2 and grid[frag[-1]]-grid[frag[0]]>=.012:
                    valid[frag]=True
                    break
        inner = nodes[valid]
        path = None
        if crossing is not None:
            cross = np.asarray(crossing)
            path = float(np.linalg.norm(anchors-cross,axis=1).sum())
        chain = np.vstack((anchors[0],inner,anchors[1]))
        edges = np.linalg.norm(np.diff(chain, axis=0),axis=1)
        ds = np.diff(np.r_[station,grid[valid],right])
        hidden = ds > .018
        arc = float(edges.sum())
        upper = float(np.where(hidden, np.maximum(ds,edges), edges).sum())
        # An identified point must be reachable from each registered grip.
        reach = (np.linalg.norm(inner-anchors[0],axis=1)<=grid[valid]-station+.006) & (
            np.linalg.norm(inner-anchors[1],axis=1)<=right-grid[valid]+.006)
        absolute_ok = terminal is None or abs(float(terminal)-right) <= .018
        # Two separated observations must belong to the ordered free span.
        evidence = bool(len(inner)>=2 and reach.all() and np.ptp(grid[valid]) >= .012)
        # The fitted model may attach a stereo fragment to an incorrect
        # grid index. Rebuild the interval from ordered measured points and
        # these same two FK anchors, never from the planning span.
        fragment = _visible_span_candidate(stereo, anchors, crossing)
        # A unique stereo component bearing the measured peg crossing is
        # identity evidence. Its length is tested separately below.
        paired = bool(path is not None and terminal is not None and fragment
                      and 'rejected' not in fragment)
        if fragment is not None and 'rejected' in fragment:
            evidence = False
            if 'excluded_arc_m' in fragment:
                arc = max(arc,fragment['excluded_arc_m'])
                upper = max(upper,arc)
        elif fragment is not None:
            arc = fragment['left_m']+fragment['middle_m']+fragment['right_m']
            upper = max(arc,min(length,right-station))
            # Both hidden legs must fit simultaneously. A conflicting measured
            # fragment is a veto, never an invitation to try a shorter one.
            evidence = arc <= min(length,right-station)+.003
        self.candidate = dict(endpoints_m=anchors.tolist(), station_m=float(station),
            stereo_fragment=fragment, independent_peg=paired,
            gap_m=float(gap), chord_m=chord, arc_interval_m=[arc,upper], path_m=path,
            registered_span_m=float(length), visible=int(valid.sum()), absolute_m=float(absolute),
            visible_total=int(visible_ids.size), unreachable=int((~reach).sum()),
            terminal_m=None if terminal is None else float(terminal))
        return self.observe(station,gap,chord=chord,arc=arc,supported=supported,
            absolute=absolute,right=right,path=path,visible=evidence,terminal_ok=absolute_ok,
            independent_peg=paired)

    def observe(self, station, gap, *, chord, arc, supported, absolute, right, path=None,
                visible=True, terminal_ok=True, independent_peg=True):
        """A chord cannot detect a common station shift. Keep an immutable hand reference."""
        last = self.filtered_s
        self.observed_s = float(station) if np.isfinite(station) else None
        self.path_m = path
        length = self.right_s-self.registered_s
        # Direct observe() accepts an independently paired path. associate()
        # always supplies its explicit pre-length branch decision.
        tracked = getattr(self, 'track_conflict', False)
        fragment = self.candidate.get('stereo_fragment')
        wrong = bool(fragment and fragment.get('rejected'))
        continuous = (0. <= gap <= .006 and abs(station-last) <= .008 and
                      (self._previous is None or abs(station-self._previous) <= .003))
        anchored = (terminal_ok and abs(station-absolute) <= .008
                    and abs(station-self.registered_s) <= .008 and abs(right-self.right_s) <= .003)
        credible = bool(independent_peg and supported and anchored and continuous and not wrong
                        and path is not None and np.isfinite(path) and path > 0.)
        over = path is not None and path > length+.003
        if tracked:
            self.candidate['path_credible'] = credible
            if over and not credible:
                # Reject this sample, preserving the previous anchor, interval
                # and any actual fault. Censoring cannot clear a contradiction.
                self.observed_s = self.path_m = self._previous = None
                self.votes, self.confidence = 0, 'ambiguous'
                self.reasons = ('censored_fragment',)
                self.geometry_reasons = ('peg_path',)
                self.rejection_set = tuple(name for name,bad in (
                    ('peg_conflict', True), ('anchor_gap', gap > .006),
                    ('wrong_branch', wrong or not anchored), ('contact_loss', not supported),
                    ('arc_excess', arc > length+.008), ('station_jump', abs(station-last) > .003),
                ) if bad)
                return self.filtered_s
        if over and credible:
            if self.conflict_source in (None, 'peg_path', 'search_boundary_hit'):
                self.mark_conflict('peg_path')
        elif not tracked:
            self.contradiction = bool(over)
            self.conflict_source = None
        elif (self.contradiction and credible and visible and chord-.001 <= arc <= length+.008
              and chord <= length+.003 and right-station <= length+.003):
            self.confirm_path(self.sample_tick,self.anchor_epoch,path,independent=True)
        self.geometry_reasons = tuple(k for k,ok in (
            ('visible_span',visible), ('fk_chord',chord <= length+.003),
            ('arc_short',chord-.001 <= arc), ('arc_long',arc <= length+.008),
            ('peg_path',not self.contradiction)) if not ok)
        tests = dict(
            continuous=continuous,
            geometry=not self.geometry_reasons,
            contact=supported,
            span=(right-station <= length+.003),
            absolute=anchored)
        problems = dict(
            missing_observation=not visible and fragment is None,
            wrong_branch=wrong or not tests['absolute'],
            station_jump=abs(station-last) > .003 or (
                self._previous is not None and abs(station-self._previous) > .003),
            anchor_gap=gap > .006, arc_excess=not tests['span'] or arc > length+.008
                or (fragment is not None and not wrong and not visible),
            chord_infeasible=chord > length+.003 or arc < chord-.001,
            peg_conflict=self.contradiction, contact_loss=not supported)
        self.rejection_set = tuple(k for k,v in problems.items() if v)
        self.reasons = tuple(k for k, ok in tests.items() if not ok)
        if self.reasons or abs(station-last) > .003:
            if self.confidence != 'ambiguous':
                self.votes = 0
            self.confidence = 'ambiguous'
        self._previous = self.observed_s if tests['absolute'] else None
        self.votes = min(4, self.votes+1) if not self.reasons else 0
        if self.confidence != 'ambiguous' or self.votes >= 4:
            self.filtered_s = float(station)
            self.confidence = 'observed'
        # Include the original anchor even after a visually convincing recovery.
        error = .008 if self.confidence == 'ambiguous' else .0015
        self.station_interval = (min(self.registered_s, self.filtered_s-error),
                                 max(self.registered_s, self.filtered_s+error))
        return self.filtered_s

    def secure_interval(self):
        if self.independent_interval is not None:
            a,b=self.station_interval
            lo,hi=self.independent_interval
            self.station_interval=(min(a,lo),max(b,hi))

    def radial(self, step, axis, grip, crossing):
        """Enforce nonextension for the full crossing uncertainty ball by Cauchy-Schwarz."""
        if self.station_interval is None or crossing is None:
            return None
        leg = np.subtract(grip, crossing)
        direction = leg-axis*(axis @ leg)
        norm = np.linalg.norm(direction)
        if norm < 1.e-8:
            return None
        step = -direction*(min(.00035, np.linalg.norm(step))/norm)
        uncertainty = self.station_interval[1]-self.station_interval[0]
        worst = 2.*(leg @ step+uncertainty*np.linalg.norm(step))+step @ step
        return step if worst < 0. and abs(step @ axis) < 1.e-9 else None


@dataclass
class TipBelief:
    verified_tick: int = -100
    invalidated: str | None = None

    def update(self, tick, fresh, *, fault=None):
        if fault:
            self.verified_tick, self.invalidated = -100, fault
        elif fresh:
            self.verified_tick, self.invalidated = tick, None
        return 0 <= tick-self.verified_tick <= 6


@dataclass(frozen=True)
class BoreEvidence:
    trusted: bool
    upper_m: float
    exit_confirmed: bool
    release_ready: bool

    def tier(self, advancing=False):
        if self.exit_confirmed:
            return 'RELEASE_READY' if self.release_ready else 'EXIT_CONFIRMED'
        if not self.trusted:
            return 'OBSERVE'
        if self.upper_m < -.005:
            return 'FAR_APPROACH'
        return 'OCCLUDED_ADVANCE' if advancing else 'MOUTH_ALIGN'


@dataclass(frozen=True)
class MotionIntent:
    tier: str
    requested_m: float
    blockers: tuple


@dataclass
class ExecutionFeedback:
    attempts: int = 0
    spent: float = 0.
    last_tick: int = -100
    last_step_m: float = 0.

    def commit(self, tick, delta, axis, *, resuming=False, start_burst=False):
        step = float(np.linalg.norm(delta))
        if step <= 1.e-9 or abs(delta @ axis) > 1.e-8 or tick <= self.last_tick:
            return
        if start_burst or (tick != self.last_tick+1 and not resuming):
            self.attempts += 1
        self.last_step_m = step
        self.spent += step
        self.last_tick = tick



@dataclass
class AppearanceShadow:
    """Contrast relative to local low-probability flanks. Never authorizes movement."""
    mean: np.ndarray | None = None
    covariance: np.ndarray | None = None
    count: int = 0

    def evaluate(self, rgb, probability, *, calibrate):
        p = np.asarray(probability)
        threshold = 1. if p.dtype.kind == 'f' and p.max() <= 1. else 255.
        # Take disjoint, transverse samples along mask ridges. Find both flanks
        # outside the measured width before subsampling. No wire colour prior.
        mask = p >= threshold*(.70 if calibrate else .35)
        rgb = np.asarray(rgb)[:3]
        scale = 255. if rgb.dtype.kind == 'f' and rgb.max() <= 1. else 1.
        data = []
        used_xy = np.zeros_like(mask)
        for vertical in (False, True):
            # A scan line normal to the dominant local tangent is the shorter
            # of its two axis-aligned cross sections. Reject very broad regions.
            m = mask.T if vertical else mask
            edges = np.diff(m.astype(np.int8),axis=1,prepend=np.int8(0),append=np.int8(0))
            row, a = np.nonzero(edges==1)
            b = np.nonzero(edges==-1)[1]
            width = b-a
            valid = (width>=1) & (width<=20)
            row,a,b,width = (v[valid] for v in (row,a,b,width))
            if not row.size:
                continue
            x = (a+b-1)//2
            src = p.T if vertical else p
            # Allow asymmetric background distance, but never sample across
            # another high-probability wire or use a crop edge as background.
            dist = np.arange(1,25)[None,:]
            idx = np.stack((a[:,None]-dist,b[:,None]-1+dist))
            within = (idx>=0)&(idx<src.shape[1])
            vals = src[row[:,None],np.clip(idx,0,src.shape[1]-1)]
            flank = (within & (vals<=threshold*.12) &
                     (dist>=np.maximum(2,width[:,None]//2)) &
                     ~np.logical_or.accumulate(vals>=threshold*.70,axis=2))
            ok = flank.any(axis=-1).all(axis=0)
            ij = np.nonzero(ok)[0]
            if not len(ij):
                continue
            l,r = np.take_along_axis(idx,flank.argmax(axis=2)[...,None],axis=2)[:,:,0][:,ij]
            y,x = row[ij],x[ij]
            seen = used_xy.T if vertical else used_xy
            fresh = ~seen[y,x]
            seen[y,x] = True
            y,x,l,r = (v[fresh] for v in (y,x,l,r))
            if not len(x):
                continue
            img = rgb.transpose(0,2,1) if vertical else rgb
            diff = img[:,y,x].astype(float)-.5*(img[:,y,l].astype(float)+img[:,y,r].astype(float))
            data.append(diff.T*scale)
        points = np.vstack(data) if data else np.empty((0,3))
        if len(points)>96:
            points=points[np.linspace(0,len(points)-1,96,dtype=int)]
        if calibrate and len(points)>=8:
            center = np.median(points,axis=0)
            offsets = points-center
            used = np.linalg.norm(offsets,axis=1) <= max(8.,np.median(np.linalg.norm(offsets,axis=1))*1.8)
            if used.sum()>=6 and np.linalg.norm(center)>8.:
                delta = points[used]-center
                cov = delta.T@delta/len(delta)+np.eye(3)*25.
                alpha = 1./min(12, self.count+1)
                self.mean = center if self.mean is None else (1.-alpha)*self.mean+alpha*center
                self.covariance = cov if self.covariance is None else (1.-alpha)*self.covariance+alpha*cov
                self.count += 1
        result = dict(calibrations=self.count, pixels=len(points), quality=0., accepted=False)
        if self.mean is not None:
            direction = np.linalg.solve(self.covariance, self.mean)
            snr = float(np.sqrt(self.mean@direction))
            similarity = points@direction/max(snr**2, 1.e-9)
            residual = points-self.mean
            md2 = np.sum(residual*(residual@np.linalg.inv(self.covariance)), axis=1)
            fraction = float(np.mean((md2<9.) & (similarity>.45))) if len(points) else 0.
            quality = float(np.clip(fraction*min(1.,snr/4.)*min(1.,len(points)/12.),0.,1.))
            result.update(contrast=self.mean.tolist(), covariance=self.covariance.tolist(), snr=snr,
                          projection=float(np.median(similarity)) if len(points) else None,
                          mahalanobis2=float(np.median(md2)) if len(points) else None,
                          quality=quality, accepted=bool(self.count>=3 and quality>=.55))
        return result



@dataclass
class PegCrossingBelief:
    '''Only a newly measured, fully seated crossing can reset the travel clock.'''
    tick: int = -1
    branch: int | None = None
    crossing: np.ndarray | None = None
    segment: np.ndarray | None = None
    tangent: np.ndarray | None = None
    hands: np.ndarray | None = None
    age: int = 0
    travel: float = 0.
    uncertainty: float = 0.
    reason: str = 'unobserved'
    roi_center: np.ndarray | None = None
    roi_tangent: np.ndarray | None = None
    depth_tracks: dict = field(default_factory=dict)
    optical_axial_error: float = 0.
    candidate: np.ndarray | None = None
    candidate_tick: int = -1

    margin_pending: bool = False
    margin_candidate: np.ndarray | None = None
    margin_tick: int = -1

    visual_point: np.ndarray | None = None
    visual_vector: np.ndarray | None = None
    visual_grips: np.ndarray | None = None
    bound_tick: int = -1
    interval_tick: int = -1
    bound_radius: float = 0.

    # Only the qualified tabletop control loop enables this observer.
    continuous: bool = False
    state: str = 'REOBSERVE_REQUIRED'
    state_tick: int = -1
    anchor_tick: int = -1
    anchor_margin: float = 0.
    anchor_side: float = 0.
    margin_lower: float = -1.
    variance: float = 0.
    systematic: float = 0.
    deform: float = 0.
    previous_fk: np.ndarray | None = None
    previous_slip: float = 0.
    degraded_m: float = 0.
    degraded_age: int = 0
    verified_run: int = 0
    cusum: float = 0.
    negative_count: int = 0
    opposite_run: int = 0
    last_exposure: object = None
    immediate_stop: bool = False
    observation: dict = field(default_factory=dict)

    # A lease on a measured component for this exposure only. Never write the
    # global material grid, support points, epoch, or visual vote history here.
    local_lease: object = None

    def staged_exposure(self, tick, data, *, fresh, held, slip):
        # COARSE_ALIGN owns continuous degradation, votes and recovery.
        # Staged operation consumes a separate, current-exposure-only filter.
        view=getattr(self,'staged_filter',None)
        if view is None:
            view=self.staged_filter=PegCrossingBelief(continuous=True)
        view.observation=data
        view.classify(tick,held=held,slip=slip,visual=fresh,negative=bool(
            self.immediate_stop or data.get('opposite') or data.get('conflict')))
        return view

    def working_branch(self, tick, crossing, points, hands, center, half, radius, above):
        prior = getattr(self, 'local_lease', None)
        self.local_lease = None
        obs = self.observation
        if (not self.continuous or self.state != 'VISUAL_CONFIRMED' or self.anchor_tick != tick
                or self.immediate_stop or self.margin_pending or self.margin_lower < .002
                or obs.get('tick') != tick or not obs.get('topology') or obs.get('conflict')
                or obs.get('opposite') or crossing is None or points is None or hands is None):
            return None
        q, seg, fk = [np.asarray(x, dtype=float) for x in (crossing, points, hands)]
        if (seg.ndim != 2 or seg.shape[1] != 3 or len(seg)<2 or fk.shape!=(2,3)
                or not all(np.isfinite(x).all() for x in (q,seg,fk))):
            return None
        if seg[0,1] > seg[-1,1]:
            seg=seg[::-1]
        dy=seg[:,1]-center[1]
        ids=np.flatnonzero(np.diff(np.signbit(dy)))
        if len(ids)!=1:
            return None
        i=int(ids[0])
        edge=seg[i+1]-seg[i]
        if (edge[1]<=.35*np.linalg.norm(edge) or np.linalg.norm(edge)>.030
                or np.linalg.norm(seg[i]-dy[i]*edge/edge[1]-q)>1.e-6):
            return None
        reserve=max(self.anchor_margin-self.margin_lower, .00025)
        if not np.isfinite(reserve) or reserve>.010:
            return None
        # Intersect the measured branch with the outside of the cylinder.
        # Crossing a peg plane in free space does not imply surface contact.
        sign=1. if above else -1.
        if (half-abs(q[0]-center[0])-reserve < .002
                or sign*(q[2]-center[2]) < radius+reserve):
            return None
        travel=0.
        if prior is not None and prior[0]==tick-1:
            travel=float(np.linalg.norm(fk-prior[3],axis=1).sum())
            if np.linalg.norm(q-prior[1])>prior[4]+reserve+travel+.004:
                return None
        self.local_lease=(tick,q.copy(),seg.copy(),fk.copy(),reserve)
        return self.local_lease

    def classify(self, tick, *, held, slip, visual, negative):
        """Filter optical evidence once. No propagation may create a stage vote."""
        if tick == self.state_tick or self.state == 'LOSS_CONFIRMED':
            return self.state
        data = self.observation if self.observation.get('tick') == tick else {}
        fresh = data.get('exposure')
        distinct = fresh is not None and fresh != self.last_exposure
        gap = tick-self.state_tick
        self.state_tick = tick
        self.state = 'REOBSERVE_REQUIRED'
        self.immediate_stop = bool(negative)
        h = data.get('depth')
        sigma = float(data.get('sigma', np.inf))
        side = float(data.get('side', -1.))
        opposite = bool(data.get('opposite'))
        if distinct:
            self.last_exposure = fresh
            self.opposite_run = self.opposite_run+1 if opposite and gap == 1 else int(opposite)
            if h is not None and np.isfinite(h) and np.isfinite(sigma) and sigma > 0.:
                w = .002**2/(.002**2+sigma**2)
                self.cusum = max(0., self.cusum + w*max(-3., min(3., -h/sigma)) - .5)
                if h < 0.:
                    self.negative_count += 1
                elif self.cusum == 0.:
                    self.negative_count = 0
        if self.opposite_run >= 2 or (self.cusum >= 5. and self.negative_count >= 3):
            self.state = 'LOSS_CONFIRMED'
            self.immediate_stop = True
        fk = data.get('fk')
        if (not held or not np.isfinite(slip) or slip >= .0065 or fk is None
                or not np.isfinite(fk).all() or gap != 1):
            self.anchor_tick = -1
            self.previous_fk = None
            self.verified_run = 0
        if self.previous_fk is not None:
            # Full transmitted FK travel (including motion without a command)
            # and slip are deterministic bounds, never independent noise.
            delta = float(np.linalg.norm(fk-self.previous_fk,axis=1).max())
            self.deform += delta + abs(slip-self.previous_slip) + .00005
            self.variance += .00008**2
        self.previous_fk = None if fk is None else np.array(fk,copy=True)
        self.previous_slip = slip
        self.immediate_stop |= bool(opposite or (h is not None and h + 2.*sigma <= 0.))
        if self.immediate_stop or not held or slip >= .0065 or not np.isfinite(slip) or fk is None or not np.isfinite(fk).all():
            self.verified_run = 0
            return self.state
        systematic = max(.00025, float(data.get('systematic',0.)))
        if (distinct and visual and h is not None and h >= .004 and side >= .0025
                and h-2.*sigma-systematic >= .002 and data.get('topology')):
            self.verified_run += 1
            self.anchor_tick = tick
            self.anchor_margin, self.anchor_side = h, side
            self.variance, self.systematic, self.deform = sigma**2, systematic, 0.
            self.margin_lower = h-2.*sigma-systematic
            if self.verified_run >= 2:
                self.degraded_m = 0.
                self.degraded_age = 0
            self.state = 'VISUAL_CONFIRMED'
            return self.state
        self.verified_run = 0
        self.degraded_age += 1
        self.margin_lower = self.anchor_margin-2.*self.variance**.5-self.systematic-self.deform
        if (self.anchor_tick >= 0 and self.crossing is not None and self.segment is not None
                and data.get('topology') and self.margin_lower >= .002
                and self.anchor_side-self.deform >= .0025
                and self.degraded_age <= 24 and self.degraded_m < .012
                and not self.margin_pending and not data.get('conflict')):
            self.state = 'RETENTION_CERTIFIED'
        return self.state

    def innovation(self, point, tangent, hands, span, *, independent=False):
        """Gate a measured branch before it can replace the independent crop seed.

        Changes in the path deficit account for the *same* reference span on
        both observations. They never change the material budget in the solver.
        """
        if (span <= 0. or not np.isfinite(span) or not np.isfinite(hands).all()
                or not np.isfinite(point).all() or abs(tangent[1]) < .35):
            return 'invalid_registration'
        if self.visual_point is None:
            return None
        delta = np.linalg.norm(hands-self.visual_grips,axis=1).sum()
        path = np.linalg.norm(hands-point,axis=1).sum()
        old = np.linalg.norm(self.visual_grips-self.visual_point,axis=1).sum()
        if path > max(span,old)+delta+.008:
            return 'material_innovation'
        if not independent:
            if np.linalg.norm(point-self.visual_point) > .008+min(.006,delta):
                return 'position_innovation'
            if tangent@self.visual_vector < .75:
                return 'tangent_innovation'
        return None

    def register_visual(self, point, tangent, grips):
        self.visual_point, self.visual_vector, self.visual_grips = (
            np.array(x,float,copy=True) for x in (point,tangent,grips))

    def margin_hold(self, tick, seat, point):
        """Low positive clearance is uncertain, not evidence of escape."""
        depth = seat.get('depth_margin_m', -1.)
        if point is not None and 0. < depth < .002 and seat.get('side_margin_m', -1.) >= .0025:
            self.margin_pending = True
            self.margin_candidate = None
            if not self.continuous:
                self.clear('uncertain_margin')
        elif self.margin_pending:
            if point is None:
                self.margin_candidate = None
            elif not seat['passed'] and not (.002 <= depth < .004 and seat.get('side_margin_m',-1.) >= .0025):
                self.clear('contradiction')
            else:
                valid = (self.margin_candidate is not None and tick == self.margin_tick+1
                         and np.linalg.norm(point-self.margin_candidate) <= .002)
                self.margin_candidate = np.array(point,copy=True)
                self.margin_tick = tick
                if valid:
                    self.margin_pending = False
        return self.margin_pending

    def independent(self, tick, measured):
        if measured is None:
            self.candidate = None
            return False
        point = np.asarray(measured)
        verified = (self.candidate is not None and tick == self.candidate_tick+1
                    and np.linalg.norm(point-self.candidate) <= .002)
        self.candidate, self.candidate_tick = point.copy(), tick
        return bool(verified)

    def clear(self, why):
        self.anchor_tick = -1
        self.crossing = self.segment = self.tangent = self.hands = None
        self.branch = None
        self.reason = why
        if why in ('contradiction','contact_loss','parallel'):
            self.depth_tracks.clear()
            self.optical_axial_error = 0.
            self.roi_center = self.roi_tangent = self.candidate = None
            self.visual_point = self.visual_vector = self.visual_grips = None
            self.bound_tick = -1
            self.margin_candidate = None
            self.margin_pending = False

    def observe(self, tick, cross, segment, branch, hands):
        path = np.asarray(segment, float)
        if len(path) < 2 or not np.isfinite(path).all():
            return self.clear('missing_segment')
        j = np.argmin(np.linalg.norm(path-cross, axis=1))
        step = path[min(len(path)-1,j+1)]-path[max(0,j-1)]
        if abs(step[1]) < 1.e-6:
            return self.clear('parallel')
        self.tick, self.age, self.travel, self.uncertainty = int(tick), 0, 0., 0.
        self.crossing, self.segment = np.array(cross, float), path.copy()
        self.branch, self.hands = int(branch), np.array(hands, float)
        self.tangent = step/np.linalg.norm(step)
        self.roi_center, self.roi_tangent = self.crossing.copy(), self.tangent.copy()
        self.reason = 'measured'

    def propagate(self, tick, hands, consistent):
        self.age = int(tick)-self.tick
        if self.crossing is None:
            return None
        if not consistent or self.age < 1 or self.age > 6:
            return self.clear('contradiction' if not consistent else 'expired')
        delta = np.asarray(hands)-self.hands
        self.travel += float(np.linalg.norm(delta,axis=1).max())
        self.hands = np.array(hands,float)
        self.uncertainty = self.travel + .00015*self.age
        if self.interval_tick == tick and self.bound_tick != tick:
            return self.clear('unbounded_occlusion')
        if self.bound_tick == tick:
            self.uncertainty = max(self.uncertainty, self.bound_radius)
        if not np.isfinite(self.travel) or self.travel > .002 or abs(self.tangent[1]) < .35:
            return self.clear('motion_limit')
        self.reason = 'occluded'
        return self.crossing.copy()

    def report(self):
        return dict(age=self.age, branch=self.branch, reason=self.reason,
                    retention=self.state,lower_m=self.margin_lower,retained_age=self.degraded_age,
                    retained_m=self.degraded_m,cusum=self.cusum,negative_samples=self.negative_count,
                    travel_m=self.travel, uncertainty_m=self.uncertainty,
                    tangent=None if self.tangent is None else self.tangent.tolist())


def active_tabletop(enabled, mode, policy, qualification):
    """The same tabletop pickup is used by qualification B; exclude it explicitly."""
    return (enabled and mode == 'tabletop' and policy == 'visuotactile'
            and qualification == 'full')


@dataclass
class PalmBrake:
    last: float = 0.
    clear: int = 0
    tier: int = 0
    forecast: float = 0.
    lead: float = .035
    cap: np.ndarray | None = None

    def sense(self, measured, palm, digits):
        # Substeps integrate the *drive*, not the encoder. Reset the lead at
        # that boundary as well as inhibiting further loading upstream.
        q = np.asarray(measured, float)
        forces = np.asarray(digits, float)
        if forces.shape != (5,) or q.shape != (6,):
            raise ValueError('expected opposition + five flexors and five loads')
        self.forecast = palm + 2.*max(0., palm-self.last)
        self.last = float(palm)
        peak = float(forces.max())
        contact = max(peak,palm) >= .25
        self.lead = .012 if contact else .035
        loaded = np.r_[forces[0] >= .15, forces >= .15]
        requested = (3 if palm >= 12. else 2 if palm >= 8. or peak >= 8.
                     else 2 if self.forecast >= 12. else 1 if palm >= 4. else 0)
        self.clear = self.clear+1 if palm < 2.5 and not requested else 0
        self.tier = max(requested, self.tier if self.tier >= 2 and self.clear < 4 else 0)
        cap = q + (np.where(loaded, .012, .020) if contact else .035)
        if self.tier == 1:
            cap[loaded] = q[loaded]
        if self.tier >= 2:
            cap = q.copy()
            relief = np.where(forces >= .25, np.clip(.002*forces,.004,.018),0.)
            if self.tier == 3 and requested == 3:
                relief = np.where(forces >= .25, np.maximum(relief, .012), relief)
            cap[1:] -= relief
        self.cap = cap
        return self.tier

    def constrain(self, integrated, lower):
        return np.maximum(lower, np.minimum(integrated, self.cap))


@dataclass
class ProgressBudget:
    """A moving setback target cannot earn progress or reset the hard deadline."""
    reference: np.ndarray | None = None
    best: float = np.inf
    watermark: float = np.inf
    windows: int = 0
    stalled: int = 0
    cycles: int = 0
    remaining: int = 0
    reason: str = ''

    def update(self, pocket, target, *, paused=False):
        if self.reference is None:
            self.reference = np.array(target, float, copy=True)
        self.windows += 1
        self.best = min(self.best, float(np.linalg.norm(pocket-self.reference)))
        if self.windows >= 480:
            self.reason = 'hard_limit'
        elif paused:
            return
        elif self.watermark-self.best >= .002-1.e-12:
            self.watermark = self.best
            self.stalled = self.remaining = 0
        else:
            self.stalled += 1
            if self.remaining:
                self.remaining -= 1
                if not self.remaining:
                    if self.cycles >= 2:
                        self.reason = 'stalled'
                    else:
                        self.cycles += 1
                        self.remaining = 36
            elif self.stalled >= 48:
                if self.cycles < 2:
                    self.cycles += 1
                    self.remaining = 36
                else:
                    self.reason = 'stalled'

    @property
    def phase(self):
        if self.reason:
            return self.reason
        return 'resolve' if self.remaining else 'diagnose' if self.stalled >= 24 else 'converge'


@dataclass
class LeftWrapReseat:
    """Stationary measured-angle recovery. Never integrate missed closures."""
    active: bool = False
    failed: bool = False
    elapsed: int = 0
    total: int = 0
    stable: int = 0
    events: int = 0
    successes: int = 0
    last_palm: float | None = None
    delta: np.ndarray = field(default_factory=lambda: np.zeros(6))
    cap: np.ndarray | None = None
    reason: str = 'idle'
    at_stop: np.ndarray = field(default_factory=lambda: np.zeros(6, bool))

    hold_ticks: int = 0
    steady: int = 0
    start_drive: np.ndarray | None = None
    empty_ticks: int = 0
    low_load: bool = False
    preload_start: float | None = None
    preload_force: float = 0.
    preload_ticks: int = 0
    preload_direction: int = 1
    preload_status: str = 'unchecked'

    @property
    def stationary(self):
        return self.reason in ('HOLD_VERIFY', 'preload_required', 'verify', 'contact_wait')

    hold_samples: list = field(default_factory=list)
    restart: int = 0

    probe_slot: int = 0
    probe_tried: tuple = ()
    probe_status: str = 'idle'
    probe_age: int = 0
    probe_votes: int = 0
    probe_low: float | None = None
    probe_force: float = 0.
    probe_verified: bool = False
    probe_queue: tuple = ()
    probe_rejected: tuple = ()
    probe_last: int = -1
    probe_unavailable: int = 0

    def _select_probe(self, digits):
        self.probe_slot=0
        for j in self.probe_queue:
            if j not in self.probe_tried and digits[j-1]<.03 and len(self.probe_tried)<3:
                self.probe_slot=j
                self.probe_tried+=(j,)
                self.probe_age=self.probe_votes=0
                self.probe_verified=False
                self.probe_low=self.start_drive=None
                self.probe_force=float(digits[j-1])
                self.probe_status='recruiting'
                return True
        self.active=False
        self.failed=True
        self.reason=self.probe_status='probe_support_unrecoverable'
        return False

    def recruit_unloaded(self, digits, drive, upper):
        """The L1 owner alone can reclose a stopped, unloaded flexor."""
        if self.active or self.failed or self.total>=64 or self.probe_slot:
            return False
        self.probe_queue=tuple(j for j in range(2,6) if digits[j-1]<.03 and upper[j]-drive[j]<=1.e-6)
        if not self.probe_queue and not self.probe_tried:
            self.probe_unavailable+=1
            if self.probe_unavailable>=8:
                self.reason=self.probe_status='probe_support_unrecoverable'
                self.failed=True
            else:
                self.probe_status='temporarily_unavailable'
            return False
        return self._select_probe(digits)

    def _probe_feedback(self, measured, force, palm, valid, sample):
        j=self.probe_slot
        self.probe_age+=1
        q=float(measured[j])
        if self.probe_low is None or q<self.probe_low:
            self.probe_low=q
            self.probe_force=float(force[j-1])
        if (q-self.probe_low>1.e-6 and force[j-1]>=.03 and force[j-1]>self.probe_force):
            self.probe_verified=True
        total=palm+force.sum() if sample is None else sample[1]
        tick=self.elapsed if sample is None else sample[0]
        ok=(valid and self.probe_verified and force[j-1]>=.03 and total>=4.5
            and np.count_nonzero(force>=.15)>=2)
        self.probe_votes=(self.probe_votes+1 if tick==self.probe_last+1 else 1) if ok else 0
        self.probe_last=tick
        self.reason='contact_wait'
        self.cap=np.asarray(measured,float).copy()
        if self.probe_votes>=2:
            self.active=False
            self.probe_slot=0
            self.successes+=1
            self.probe_status=self.reason='probe_restored'
        elif self.probe_age>=8:
            outcome='insufficient_support' if self.probe_verified else 'no_contact'
            self.probe_rejected+=((j,outcome),)
            if self._select_probe(force):
                self.probe_status=outcome


    def _verified_wrap(self):
        rows = self.hold_samples
        if len(rows) != 4 or not all(t[3] for t in rows):
            return False
        if any(b[0] != a[0]+1 or b[2] > a[2]+1.e-10 for a,b in zip(rows,rows[1:])):
            return False
        loads = [row[1] for row in rows]
        return sum(loads[2:]) >= sum(loads[:2]) and min(loads[2:]) >= .9*min(loads[:2])

    execution_billed: bool = False

    def update(self, measured, digits, palm, slip, valid, *, relative=False, calm=False,
               hold_sample=None):
        self.delta.fill(0.)
        self.cap = None
        probe_valid=valid
        if self.probe_slot:
            valid=relative=False
        previous = self.last_palm
        self.last_palm = float(palm)
        if self.failed or (valid and not self.active):
            return
        if not self.active:
            self.events += 1
            self.elapsed = self.stable = self.empty_ticks = self.steady = 0
            self.hold_ticks = 0
            self.hold_samples.clear()
            self.restart = 0
            self.start_drive = None
            self.preload_start = None
            self.preload_ticks = 0
            self.preload_status = 'unchecked'
            self.active = True
        self.stable = self.stable+1 if valid else 0
        force = np.asarray(digits,float)
        predicted = palm + 2.*max(0.,palm-previous) if previous is not None else palm
        unsafe = (not np.isfinite([palm,slip,*force]).all() or palm >= 10. or
                  predicted >= 12. or slip >= .0065 or max(force) >= 8.)
        if unsafe or self.total >= 64 or self.elapsed >= 32:
            self.active, self.failed = False, True
            self.reason = 'safety' if unsafe else 'budget'
            return
        if not self.execution_billed:
            self.total += 1
        self.elapsed += 1
        self.low_load = bool(force.sum()+palm < 4.)
        if self.probe_slot:
            self._probe_feedback(measured,force,palm,probe_valid,hold_sample)
            return
        # A transient dip is a travel veto, not evidence of a lost wrap.
        # Count new stationary contacts only; never replace missing pads by q.
        if (relative or (self.hold_ticks and valid)) and self.reason != 'preload_required':
            self.hold_ticks += 1
            self.steady = self.steady+1 if calm else 0
            self.reason = 'HOLD_VERIFY'
            self.cap = np.array(measured, float)
            # Only the active tabletop arbiter supplies a tactile history.
            if hold_sample is not None or self.hold_samples:
                self.hold_samples.append(hold_sample or (-1,0.,0.,False))
                if self.hold_ticks < 4:
                    return
                if self._verified_wrap() and valid:
                    self.restart = 3
                else:
                    self.reason = 'preload_required'
                    self.hold_ticks = self.stable = 0
                    self.hold_samples.clear()
                    return
            elif not (self.hold_ticks >= 3 and self.steady >= 2 and valid):
                if self.hold_ticks >= 4:
                    self.reason = 'preload_required'
                    self.hold_ticks = self.stable = 0
                return
            self.active = False
            self.successes += 1
            self.reason = 'held_verified'
            self.hold_ticks = 0
            return
        if self.hold_ticks:
            self.hold_ticks = self.steady = 0
            self.hold_samples.clear()
            self.start_drive = None
        if self.stable >= 4:
            self.active = False
            self.successes += 1
            self.reason = 'restored'
            return
        self.reason = 'verify' if valid else 'close'
        if not valid:
            # Select unloaded opponents first. Second attempt recruits the
            # other fingers, never adding squeeze to a loaded support.
            slots = np.flatnonzero(force < .15)
            if self.elapsed > 16:
                slots = slots[::-1]
            self.delta[1+slots[:2]] = .002
            if sum(force < .15) < 2 or force.sum()+palm < 4.:
                self.delta[1:][(force >= .15) & (force < .60)] = .001
        self.cap = np.asarray(measured,float) + self.delta

    def constrain(self, integrated, lower):
        return np.maximum(lower, np.minimum(integrated, self.cap))

    def interpolate(self, start, k, n):
        """Drive only the certified interval, once in either direction."""
        if not 1 <= k <= n or self.cap is None:
            raise ValueError('Missing certified left drive interval')
        return self.cap.copy() if k == n else start + (self.cap-start)*(k/n)

    def drive_step(self, drive, lower, upper, digits, *, reserve=0.):
        """Limit the move before certification, preserving the support preload.

        At a flexion stop, take up to 8 mrad off *unloaded* fingers only,
        then re-close through that small range within this 16-window attempt.
        Never use the other hand's motion as evidence of a left-hand command.
        """
        q = np.asarray(drive, float)
        tick = (self.elapsed-1) % 16
        if self.probe_slot:
            j=self.probe_slot
            self.delta.fill(0.)
            if self.start_drive is None:
                self.start_drive=q.copy()
            if 1<=self.probe_age<=4 and digits[j-1]<.03 and not self.probe_verified:
                target=np.clip(self.start_drive[j]-(.0016 if self.probe_age<=2 else 0.),lower[j],upper[j])
                self.delta[j]=np.clip(target-q[j],-.0008,.0008)
            self.cap=q+self.delta
            self.reason=('contact_wait' if abs(self.delta[j])<1.e-10 else
                         'unloaded_release' if self.delta[j]<0. else 'reclose')
            return self.delta
        if self.stationary:
            self.cap = q.copy()
            self.delta.fill(0.)
            return self.delta
        if reserve > 0. and not self.stable:
            # Reserve the stopped, unloaded opponents before the headroom filter.
            # A reclose may return to its start, never add squeeze at the stop.
            loads = np.asarray(digits, float)
            measured = self.cap-self.delta
            room = upper-np.maximum(q, measured)
            # On a weak K3 hand-off check whether any contact can actually
            # be recruited. A fully curled free hand cannot add normal force
            # by cycling the same flexors. Probe opposed thumb preload locally.
            # Reserve opposition trim for a seated palm/thumb pair. A
            # weak contact (<1 N on either side) needs flexor recruitment.
            opposed = (self.low_load and self.last_palm>=1. and 1.<=loads[0]<8.
                       and 1.<=measured[0]<=1.397 and .50<=measured[1]<1.025
                       and .5*self.last_palm<=loads[0]<=2.*self.last_palm
                       and max(loads[1:])<.03)
            blocked = np.all(room[2:]<=reserve) and q[1]>=1.01-1.e-6
            if opposed and blocked and 1.<=q[0]<=1.38:
                if self.preload_ticks>=12:
                    self.delta.fill(0.)
                    self.cap = q.copy()
                    self.active, self.failed = False, True
                    self.reason = self.preload_status = 'preload_limit'
                    return self.delta
                load = float(self.last_palm+loads.sum())
                if self.preload_start is None:
                    self.preload_start = float(q[0])
                    self.preload_force = load
                    self.preload_direction = 1 if q[0]+.004<=min(1.38,upper[0]) else -1
                self.delta.fill(0.)
                self.preload_ticks += 1
                if self.preload_ticks in (4,10) and load<self.preload_force+.08:
                    if self.preload_ticks==4:
                        self.preload_direction *= -1
                        self.preload_force = load
                    else:
                        self.active,self.failed,self.reason = False,True,'preload_no_gain'
                        self.preload_status = self.reason
                        self.cap = q.copy()
                        return self.delta
                lo = max(lower[0],1.,self.preload_start-.004)
                hi = min(upper[0],1.38,self.preload_start+.004)
                self.delta[0] = np.clip(q[0]+.0008*self.preload_direction,lo,hi)-q[0]
                self.reason = self.preload_status = 'opposition_trim'
                self.cap = q+self.delta
                return self.delta
            self.preload_status = 'contact_recovered' if not self.low_load else 'flexor_recovery'
            usable = (room[1:] > reserve+1.e-12) & (loads < .60)
            slots = np.flatnonzero(usable)
            if self.elapsed > 16:
                slots = slots[::-1]
            slots = slots[np.argsort(loads[slots], kind='stable')][:2]
            self.delta.fill(0.)
            self.delta[1+slots] = np.minimum(room[1+slots]-reserve,
                                                  np.where(loads[slots] < .15, .002, .001))
            self.cap = measured+self.delta
            if tick == 0 or self.start_drive is None:
                self.start_drive = q.copy()
                self.at_stop.fill(False)
                free = np.flatnonzero((loads[1:] < .03) & (room[2:] <= reserve))
                if self.elapsed > 16:
                    free = free[::-1]
                if not len(slots):
                    self.at_stop[free[:2]+2] = True
            self.at_stop[2:] &= loads[1:] < .03
            step = np.maximum(0.,np.minimum(self.delta,self.cap-q))
            if self.at_stop.any():
                use = self.at_stop
                if tick < 4:
                    step[use] = np.maximum(-.002, np.maximum(lower[use],self.start_drive[use]-.008)-q[use])
                    self.reason = 'unloaded_release'
                else:
                    step[use] = np.clip(self.start_drive[use]-q[use],0.,.008/12.)
                    self.reason = 'reclose'
            # q[0] holds opposition. Only preload q[1] inside the normal
            # power-wrap envelope and with an actual, weak thumb contact.
            if (not len(slots) and self.low_load and 1. <= measured[0] <= 1.397
                    and .03 <= loads[0] < 1.2 and self.last_palm >= .35):
                cap = min(1.01, upper[1], measured[1]+.020, self.start_drive[1]+.006)
                step[1] = np.clip(.001*(1.2-loads[0]),0.,min(.001,max(0.,cap-q[1])))
            step = np.clip(step, np.maximum(-.002,lower-q), np.minimum(.002,upper-q))
            self.empty_ticks = self.empty_ticks+1 if not np.any(abs(step)>1.e-8) else 0
            if self.empty_ticks:
                self.reason = 'contact_wait'
                if self.empty_ticks >= 4:
                    self.active, self.failed, self.reason = False, True, 'no_safe_flexor'
            self.delta[:] = step
            self.cap = q+step
            return self.delta
        free = np.r_[False, np.asarray(digits, float) < .03]
        if tick == 0:
            self.at_stop = free & (upper-q <= .002) & (self.delta > 0.)
        self.at_stop &= free
        requested = self.delta.copy()
        step = np.minimum(requested, np.minimum(self.cap, upper)-q).clip(min=0.)
        if not self.stable:
            if tick < 4 and self.at_stop.any():
                step[self.at_stop] = np.maximum(-.002, lower[self.at_stop]-q[self.at_stop])
                self.reason = 'unloaded_release'
            elif self.at_stop.any():
                step[self.at_stop] = np.minimum(step[self.at_stop], .008/12.)
                self.reason = 'reclose'
            if not np.any(np.abs(step) > 1.e-8):
                self.active, self.failed, self.reason = False, True, (
                    'no_safe_flexor' if reserve else 'joint_limit')
                step.fill(0.)
        self.delta[:] = step
        # Stationary loaded joints keep their established setpoints. Do not
        # silently change the certified target at the physics substeps.
        self.cap = q+step
        return self.delta

    def report(self):
        return dict(active=self.active, failed=self.failed, phase=self.reason,
                    events=self.events, successes=self.successes, windows=self.total,
                    tick=self.elapsed, attempt=(self.elapsed+15)//16, stable=self.stable,
                    hold_ticks=self.hold_ticks, calm=self.steady, empty_ticks=self.empty_ticks,
                    preload=self.preload_status, preload_ticks=self.preload_ticks,
                    probe_slot=self.probe_slot,probe_tried=self.probe_tried,probe_rejected=self.probe_rejected,
                    probe_age=self.probe_age,
                    probe_contact=bool(self.probe_verified),probe_votes=self.probe_votes,probe_status=self.probe_status,
                    delta=self.delta.tolist())


@dataclass
class PegRestore:
    """Bound both exposure time and cumulative certified motion."""
    windows: int = 0
    spent: float = 0.
    exhausted: bool = False
    permit: bool = False
    status: str = 'idle'
    last_m: float = 0.
    rejection: str | None = None
    executed: int = 0
    waiting: int = 0
    denied: int = 0
    dropout: int = 0
    visual_waits: int = 0
    wait_reason: str | None = None
    min_step_m: float = .00001

    lifetime: int = 0
    clear_votes: int = 0
    last_visual: int = -2
    # Diagnostics are separate from consecutive full-clear votes.
    branch_frames: int = 0
    branch_tick: int = -2

    @property
    def wide_search(self):
        return self.lifetime >= 12

    split: bool = False
    preemptions: int = 0
    sdf_refusals: int = 0
    effective_waits: int = 0
    last_feedback_tick: int = -1
    visual_limit: int = 12
    progress: RecoveryWatermark | None = None
    event_ticks: int = 0
    grip_error: float | None = None
    credit_tick: int = -1

    @property
    def tier(self):
        return 1 if self.event_ticks<3 else 2 if self.event_ticks<7 else 3

    def observe_progress(self,tick,distance,margin):
        if self.progress is not None and self.progress.advance(tick,distance,margin):
            self.visual_waits=0
            self.credit_tick=tick

    def plan(self, evidence, eligible, level, fresh, tick):
        """Plan from the last committed displacement. Only feedback debits budgets."""
        self.permit = False
        self.wait_reason = None
        if evidence == 'reliable' and fresh:
            if self.last_visual != tick:
                self.clear_votes = self.clear_votes+1 if tick==self.last_visual+1 else 1
                self.last_visual = tick
            if self.clear_votes >= 2:
                self.dropout = self.windows = self.visual_waits = self.event_ticks = 0
            return
        self.clear_votes = 0
        if not eligible or level != 3 or evidence == 'retained':
            return
        self.dropout += 1
        if (self.visual_waits >= self.visual_limit or self.windows >= 24 or self.lifetime >= 64
                or self.event_ticks>=24):
            self.exhausted = True
            self.wait_reason = ('global_timeout' if self.lifetime>=64 else
                                'event_timeout' if max(self.windows,self.event_ticks)>=24 else 'visual_timeout')
        elif evidence == 'real_loss':
            self.wait_reason = 'negative_evidence'
        elif .002-self.spent < self.min_step_m:
            self.wait_reason = 'displacement_spent'
        elif ((evidence=='directional' and self.progress is None) or
              (self.progress is not None and self.tier==3 and evidence in ('directional','bounded_occlusion'))):
            self.permit = True
        else:
            self.wait_reason = 'no_certified_branch'

    def settle(self, tick, delta, evidence, rejection=None, *, preempted=False, escape=False):
        if tick == self.last_feedback_tick:
            return
        self.last_feedback_tick = tick
        self.last_m = float(np.linalg.norm(delta,axis=1).max())
        self.rejection = rejection
        if (self.progress is not None and not preempted and evidence not in ('reliable','retained')
                and (not rejection or self.last_m>0.)):
            self.event_ticks+=1
        if self.last_m > 0.:
            self.executed += 1
            if self.permit or escape:
                self.lifetime += 1
                self.windows += 1
                self.spent += self.last_m
                self.status = 'recovery_step'
            else:
                self.status = 'executed'
        elif preempted:
            self.preemptions += 1
            self.status = 'preempted'
        elif rejection:
            self.denied += 1
            self.sdf_refusals += int('sdf' in rejection)
            self.status = 'rejected'
        elif evidence not in ('reliable','retained'):
            self.waiting += 1
            self.effective_waits += 1
            self.visual_waits += 1
            self.lifetime += 1
            self.status = 'observation_wait'
        else:
            self.status = 'stationary'
        self.permit = False

    def visual_step(self, evidence, eligible, level, *, fresh=None, tick=None, branch_fresh=False):
        if self.split:
            return self.plan(evidence,eligible,level,fresh,tick)
        """Clock a visual outage separately from the non-refundable displacement."""
        self.permit = False
        self.wait_reason = None
        if tick is not None and tick != self.branch_tick:
            contiguous = tick == self.branch_tick+1
            self.branch_tick = tick
            self.branch_frames = (1+int(contiguous)*self.branch_frames
                                  if branch_fresh and evidence in ('directional','reliable') else 0)
        if evidence == 'reliable':
            if fresh is None:
                # Standalone legacy caller with no stereo observation clock.
                self.dropout = self.visual_waits = 0
                if level == 4 and not self.exhausted:
                    self.windows = 0
            elif fresh and tick is not None and tick != self.last_visual:
                self.clear_votes = min(2,self.clear_votes+1) if tick==self.last_visual+1 else 1
                self.last_visual = tick
                if self.clear_votes>=2 and not self.exhausted:
                    self.dropout = self.visual_waits = self.windows = 0
            return
        self.clear_votes = 0
        if evidence == 'real_loss':
            self.wait_reason = 'negative_evidence'
            return
        if level != 3 or not eligible or self.exhausted:
            return
        if self.lifetime >= 64:
            self.wait_reason,self.exhausted = 'global_timeout',True
            return
        self.lifetime += 1
        self.dropout += 1
        if self.visual_waits >= 12 or self.windows >= 24:
            self.wait_reason = 'visual_timeout' if self.visual_waits >= 12 else 'event_timeout'
            self.exhausted = True
            return
        if self.dropout == 1 and evidence != 'directional':
            self.wait_reason = 'first_dropout'
        elif .002-self.spent < self.min_step_m:
            self.wait_reason = 'displacement_spent'
        elif evidence not in ('directional','short_occlusion','bounded_occlusion'):
            self.wait_reason = 'no_certified_branch'
        if self.wait_reason:
            self.windows += 1
        else:
            self.begin(evidence, True)

    def begin(self, evidence, eligible):
        self.permit = False
        if self.exhausted or not eligible:
            return False
        if self.windows >= 24 or self.spent >= .002-1.e-12:
            self.exhausted = True
            return False
        self.windows += 1
        self.permit = evidence in ('directional', 'short_occlusion','bounded_occlusion')
        return True

    def commit(self, delta, rejection=None):
        self.last_m = float(np.linalg.norm(delta, axis=1).max())
        self.rejection = rejection
        if self.dropout and not self.clear_votes and self.last_m <= 1.e-12:
            self.visual_waits += 1
        if self.last_m > 1.e-12:
            self.executed += 1
            self.status = 'executed'
            if self.permit:
                self.spent += self.last_m
        elif rejection:
            self.denied += 1
            self.status = 'rejected'
        else:
            self.waiting += 1
            self.status = 'observation_wait'
        self.permit = False

    def feedback(self):
        return dict(status=self.status, rejection=self.rejection, executed_m=self.last_m,
                    spent_m=self.spent, elapsed=self.windows, executions=self.executed,
                    waiting=self.waiting, denied=self.denied, dropout=self.dropout,
                    visual_waits=self.visual_waits, wait_reason=self.wait_reason,
                    preemptions=self.preemptions,sdf_refusals=self.sdf_refusals,
                    effective_waits=self.effective_waits,global_effective=self.lifetime)


@dataclass
class LeftAnchor:
    """Tactile opposition can hold a stationary wrap without authorizing transport."""
    held: bool = False
    movable: bool = False
    support: int = 0
    transport: int = 0
    last_total: float | None = None
    last_slip: float | None = None
    last_tick: int = -2
    geometry: bool = False
    totals: list[float] = field(default_factory=list)

    absolute: bool = False
    relative: bool = False
    calm: bool = False
    reason: str = 'unobserved'

    @staticmethod
    def current_support(contacts, q, slip):
        # The optical pass precedes arbiter.observe. Never combine a current
        # one-pad reading with last window's contact geometry.
        total, palm = contacts['left_total_n'], contacts['left_palm_n']
        digits, loads = contacts['left_loaded_digits'], contacts.get('left_digit_loads_n')
        # Only the opposed thumb can replace the second digit. Reject a
        # closed empty pocket, unmatched loads and a brush on the housing.
        geometry = bool(digits == 1 and loads is not None and len(loads)==5
                             and np.isfinite(loads).all() and .5*palm <= loads[0] <= 2.*palm
                             and min(palm,loads[0]) >= .35 and max(loads[1:]) < .03
                             and abs(total-palm-sum(loads)) <= .15*total
                             and q is not None and 1. <= q[0] <= 1.397 and .50 <= q[1] < 1.025)
        absolute = bool(np.isfinite([total,palm,slip]).all() and total >= 4.
                             and palm >= .35 and 0. <= slip < .0065 and (digits>=2 or geometry))
        return geometry, absolute

    def observe(self, tick, contacts, q, slip):
        # Pad forces come from the tactile wire channels, not joint torques
        # or the palm self-collision force. Do not use node IDs or stations.
        total, digits = contacts['left_total_n'], contacts['left_loaded_digits']
        palm = contacts['left_palm_n']
        consecutive = self.last_tick+1 == tick
        # A single relative dip vetoes left travel immediately. Do not
        # command a squeeze on an otherwise loaded, stable two-pad wrap:
        # compare two sustained low samples to the preceding median.
        if not consecutive:
            self.totals.clear()
        self.totals = [*self.totals[-4:],float(total)]
        falling = (len(self.totals) >= 3 and
                   max(self.totals[-2:]) < .75*float(np.median(self.totals[:-2])))
        transport_stable = not consecutive or total >= .75*self.last_total
        slip_stable = not consecutive or slip <= self.last_slip + .00015
        self.calm = bool(consecutive and slip_stable and total >= .9*self.last_total)
        self.last_tick, self.last_total, self.last_slip = tick, total, slip
        self.geometry, self.absolute = self.current_support(contacts, q, slip)
        self.relative = bool(self.absolute and slip_stable and
                             (falling or (digits == 1 and not transport_stable)))
        valid = self.absolute and slip_stable and not self.relative
        self.reason = ('supported' if valid else 'relative_dip' if self.relative else
                       'total' if total < 4. else 'palm' if palm < .35 else
                       'slip' if not slip_stable or slip >= .0065 else 'contact_geometry')
        self.support = min(3, self.support+1 if consecutive else 1) if valid else 0
        self.transport = (min(3,self.transport+1 if consecutive else 1)
                          if valid and transport_stable and digits >= 2 else 0)
        self.held = valid and (digits >= 2 or self.support >= 3)
        self.movable = self.transport >= 3
        return valid

    def restart_observation(self, recovery, just_verified):
        # Count tactile observations, never submitted actions or FSM ticks.
        if recovery.restart:
            if just_verified or recovery.active:
                self.transport = 0
            recovery.restart = max(0, 3-self.transport)
            self.movable = self.movable and recovery.restart == 0

    def restrict(self, action):
        if not self.movable:
            action[12:15] = 0.
            action[18:21] = 0.


@dataclass
class SendAnchorDrive:
    """Send-specific drive ownership. Never feed the unexecuted pose back."""
    emergency: bool = False
    clear: int = 0
    handback: bool = False
    relief: np.ndarray | None = None

    def sense(self, palm, digits, measured):
        if palm >= 12.:
            self.emergency = True
            self.clear = 0
        if self.emergency:
            self.clear = self.clear+1 if palm < 2.5 else 0
            self.emergency = self.clear < 4
        if self.emergency:
            self.relief = np.array(measured, float)
            loaded = np.asarray(digits) >= .25
            if palm >= 12.:
                # Distributed palm contact can precede the digit readout.
                self.relief[1:] -= .012*(loaded if loaded.any() else np.ones(5))
            elif palm >= 4.:
                self.relief[1:] -= .004*loaded

    def guard(self, requested, drive, exclusive):
        if self.emergency:
            self.handback = True
            return np.minimum(drive, self.relief)
        if exclusive:
            self.handback = True
            return drive.copy()
        if self.handback:
            self.handback = bool(np.any(requested < drive-.002))
            return np.maximum(requested, drive-.002)
        return requested


@dataclass
class InvariantArbiter:
    """One sensor pass per control window. Negative evidence acts immediately.
    Relaxing a veto requires four consecutive observations. A rejected candidate
    is feedback for the next solve, never a physical hazard measurement.
    """
    brake: PalmBrake = field(default_factory=PalmBrake)
    send_drive: SendAnchorDrive = field(default_factory=SendAnchorDrive)
    level: int = 4
    reason: str = 'nominal'
    votes: int = 0
    pending: int = -1
    peg: str = 'not_required'
    ei_quality: str = 'unknown'
    candidate_rejection: str | None = None
    held: bool = False
    required: bool = False
    wrapping: bool = False
    reach: bool = False
    tier: str = 'INVALID'
    slip: float = 0.
    active_send: bool = False
    left: LeftWrapReseat = field(default_factory=LeftWrapReseat)
    anchor: LeftAnchor = field(default_factory=LeftAnchor)
    left_wrap_valid: bool = False

    @property
    def left_anchor_held(self):
        return self.anchor.held

    @property
    def left_wrist_movable(self):
        return self.anchor.movable

    right_pinch_valid: bool = False
    latch_age: int = 0
    latch_hold: bool = False
    l1_windows: int = 0

    restore: PegRestore = field(default_factory=PegRestore)
    retention_state: str = 'REOBSERVE_REQUIRED'
    retention_speed: float = 0.

    @property
    def constrained_motion(self):
        return (self.active_send and self.held and self.tier != 'INVALID'
                and self.level == 3 and (self.peg in ('reliable','retained') or
                    (self.peg in ('directional','short_occlusion','bounded_occlusion') and self.restore.permit)))

    def retain_latch(self, established, contact, right, clear):
        weak = bool(established and contact and clear and .10 <= right < .35)
        self.latch_age = self.latch_age+1 if weak else 0
        self.latch_hold = weak and self.latch_age <= 2
        return self.latch_hold

    def sense(self, *, stage, contacts, left_q, slip, material, stiffness, fallback,
              conflict, crossing, negative, memory, tick, required, edge=False, fresh_crossing=False):
        self.reach = False
        self.wrapping = stage == 'airborne_power_wrap'
        self.required = bool(required)
        self.active_send = stage == 'thread_send' and self.required
        self.slip = float(slip)
        brake = self.brake.sense(left_q, contacts['left_palm_n'], contacts['left_digit_loads_n']) if self.wrapping else 0
        forces = contacts['right_thumb_n'], contacts['right_index_n']
        self.right_pinch_valid = bool(min(forces) >= .08 and sum(forces) >= .8-1.e-12)
        self.left_wrap_valid = bool(contacts['left_total_n'] >= 4. and contacts['left_palm_n'] >= .35
                                    and contacts['left_loaded_digits'] >= 2)
        if self.active_send:
            supported = self.anchor.observe(tick, contacts, left_q, slip)
            self.left_wrap_valid = self.left_anchor_held
            self.send_drive.sense(contacts['left_palm_n'], contacts.get('left_digit_loads_n', (0.,)*5), left_q)
            if self.send_drive.emergency:
                # The four clear ticks are the arbiter's release votes too.
                # Any new loading cancels them. The drive owns all four ticks.
                if not self.send_drive.clear:
                    brake = 3
            elif 'left_digit_loads_n' in contacts:
                # Pending static confirmation holds position without starting a
                # squeeze. Genuine deterioration alone triggers a new reseat.
                was_verifying = self.left.hold_ticks > 0
                pads = np.asarray(contacts['left_digit_loads_n'])
                total = contacts['left_total_n']
                contact = bool(self.anchor.absolute and contacts['left_loaded_digits'] >= 2
                               and np.count_nonzero(pads >= .03) >= 2 and np.all(pads >= 0.)
                               and abs(total-contacts['left_palm_n']-pads.sum()) <= .15*total)
                self.left.update(left_q, contacts['left_digit_loads_n'], contacts['left_palm_n'],
                                 slip, supported, relative=self.anchor.relative, calm=self.anchor.calm,
                                 hold_sample=(tick,total,slip,contact) if not self.anchor.geometry else None)
                if was_verifying and self.left.reason == 'held_verified' and supported:
                    self.anchor.support = 3
                    self.anchor.held = self.left_wrap_valid = True
                if self.left.active:
                    self.left_wrap_valid = False
            self.anchor.restart_observation(self.left, self.send_drive.emergency or
                ('left_digit_loads_n' in contacts and was_verifying and self.left.reason=='held_verified'))
        self.held = self.right_pinch_valid and self.left_wrap_valid
        self.ei_quality = ('unknown' if not stiffness or not np.isfinite(stiffness) or stiffness <= 0.
                           else 'conflict' if conflict else 'fallback' if fallback else 'locked')
        self.tier = material.motion_tier(self.slip)
        recent = (memory.crossing is not None and 0 < tick-memory.tick <= 6
                  and memory.travel <= .002 and (memory.interval_tick != tick or memory.bound_tick == tick))
        self.peg = ('not_required' if not self.active_send else 'real_loss' if negative
                    else 'uncertain_margin' if memory.margin_pending
                    else 'directional' if edge else 'reliable' if crossing is not None
                    else 'bounded_occlusion' if recent and memory.bound_tick == tick
                    else 'short_occlusion' if recent
                    else 'reobserve_needed')
        self.restore.split = bool(self.active_send and getattr(memory,'continuous',False))
        if self.restore.split:
            self.retention_state = memory.classify(tick,held=self.held,slip=self.slip,
                visual=fresh_crossing and crossing is not None,negative=negative)
            self.retention_speed = .5 if memory.margin_lower>=.004 else .25
            if self.restore.progress is not None:
                frame=memory.observation
                margin=None
                if (frame.get('tick')==tick and fresh_crossing and frame.get('topology')
                        and not frame.get('conflict') and not memory.immediate_stop and self.held
                        and frame.get('depth') is not None and frame.get('side',-1.)>=.0025):
                    margin=frame['depth']-2*frame['sigma']-max(.00025,frame.get('systematic',0.))
                self.restore.observe_progress(tick,self.restore.grip_error,margin)
                self.restore.grip_error=None
            if self.retention_state == 'LOSS_CONFIRMED':
                self.peg = 'real_loss'
            elif self.retention_state == 'VISUAL_CONFIRMED':
                self.peg = 'reliable'
            elif self.retention_state == 'RETENTION_CERTIFIED':
                self.peg = 'retained'
            elif (self.restore.progress is not None and self.restore.tier==3
                  and memory.bound_tick==tick and memory.interval_tick==tick
                  and memory.anchor_tick>=0 and memory.segment is not None and memory.crossing is not None
                  and memory.bound_radius>0. and memory.bound_radius<=.002
                  and memory.margin_lower-memory.bound_radius>=.002 and memory.degraded_age<=24
                  and memory.degraded_m<.012 and not memory.immediate_stop and not negative
                  and not memory.margin_pending and not memory.observation.get('conflict')
                  and memory.observation.get('depth',.004)>=.002):
                self.peg='bounded_occlusion'
            elif edge and not memory.immediate_stop and not memory.margin_pending:
                self.peg = 'directional'
            else:
                self.peg = 'reobserve_needed'
        if brake or (self.active_send and (self.slip >= .008 or contacts['left_palm_n'] >= 15.)):
            requested, reason = 0, 'palm_brake' if brake else 'safety_limit'
        elif self.active_send and not self.held:
            requested, reason = 1, 'grasp'
        elif self.active_send and self.ei_quality == 'unknown':
            requested, reason = 2, 'missing_stiffness'
        elif self.active_send and (self.peg != 'reliable' or self.tier == 'INVALID'):
            requested, reason = 3, self.peg if self.tier != 'INVALID' else 'material_invalid'
        else:
            requested, reason = 4, 'converge' if self.active_send else 'nominal'
        if requested < self.level or requested == self.level or not self.active_send:
            self.level, self.reason = requested, reason
            self.votes, self.pending = 0, -1
        else:
            self.votes = self.votes+1 if self.pending == requested else 1
            self.pending = requested
            if self.votes >= 4:
                self.level, self.reason, self.votes = requested, reason, 0

        if self.active_send and self.level == 1 and not self.left.execution_billed:
            self.l1_windows += 1
        self.restore.permit = False
        if self.active_send:
            self.restore.visual_step(self.peg, self.held, self.level, tick=tick,
                                     fresh=fresh_crossing and crossing is not None and self.held,
                                     branch_fresh=bool(fresh_crossing or edge))

    def report(self):
        return dict(level=self.level, reason=self.reason, held=self.held, peg=self.peg,
                    retention_state=self.retention_state,retention_speed=self.retention_speed,
                    peg_branch_frames=self.restore.branch_frames, peg_clear_votes=self.restore.clear_votes,
                    peg_restore_windows=self.restore.windows, peg_restore_spent_m=self.restore.spent,
                    left_valid=self.left_wrap_valid, right_valid=self.right_pinch_valid,
                    left_anchor_held=self.left_anchor_held, left_wrist_movable=self.left_wrist_movable,
                    opposed_thumb=self.anchor.geometry, control_slip_m=float(self.slip),
                    l1_windows=self.l1_windows, latch_hold=self.latch_hold,
                    material=self.tier, quality=self.ei_quality, candidate_rejection=self.candidate_rejection,
                    next_step_feasible=self.reach, active_send=self.active_send,
                    brake=self.brake.tier if self.wrapping else (3 if self.active_send and self.send_drive.emergency else 0),
                    palm_forecast=self.brake.forecast if self.wrapping else None)

@dataclass(frozen=True)
class GraspRetentionBarrier:
    """One discrete decision per physical window. Units are N and N/window."""
    hard: bool
    rho: float
    forecast: tuple
    reason: str

    @classmethod
    def evaluate(cls, pads, fault=False):
        if fault or not pads or not np.isfinite(pads).all():
            return cls(True,0.,(0.,0.),'support')
        force=pads[-1]
        prev=pads[-2] if len(pads)>1 else force
        old=pads[-3] if len(pads)>2 else prev
        loss=[max(0.,p-f) for f,p in zip(force,prev)]
        forecast=tuple(f-2.*max(k,x-p) for f,k,x,p in zip(force,loss,old,prev))
        severity=0.
        why=''
        for f,lower,d,floor,warn in zip(force,forecast,loss,(.20,.35),(.35,.80)):
            limit=.25*max(0.,f-floor)
            severity=max(severity,d/max(1.e-10,limit))
            if f<floor or lower<floor:
                why='pad_floor'
            elif f<warn and d>limit:
                why='unload'
        if min(sum(force),sum(forecast))<.80:
            why='combined_floor'
        return cls(bool(why),0. if why else .25+.75*min(1.,max(0.,2.*(1.-severity))),forecast,why)


@dataclass
class TipAuthority:
    """Tabletop send authorization. A frozen landmark has no voting or motion rights."""
    tier: str = 'lost'
    last_tick: int = -100
    epoch: object = None
    weak: int = 0
    previous: tuple | None = None
    pads: list = field(default_factory=list)
    last_slip: float | None = None
    forecast: tuple | None = None
    hard: bool = True
    authorized: bool = False
    fresh: bool = False
    issued: int = -100
    reference: tuple | None = None
    evidence: list = field(default_factory=list)
    certified_tick: int = -100
    recertifications: int = 0
    quiet: int = 0
    last_fk: np.ndarray | None = None

    image_tracking: bool = False
    registration_authorized: bool = False
    image_safe: bool = False

    @property
    def permission(self):
        if self.separate_belief and self.authorized:
            return 'ACTION_PERMITTED' if self.action_permitted else 'TIP_CERTIFIED'
        if self.registration_authorized and self.fresh and self.authorized:
            return 'REGISTRATION_AUTHORIZED'
        if self.authorized:
            return 'MOTION_AUTHORIZED'
        return 'IMAGE_TRACKING' if self.image_tracking else 'UNAVAILABLE'

    # Only active Stage D sets this before sensing a staged frame.
    separate_belief: bool = False
    action_permitted: bool = False

    @property
    def binocular_support(self):
        return self.separate_belief and self.image_safe and self.tier == 'normal'

    barrier: GraspRetentionBarrier | None = None

    def sense(self, tick, loads, slip, *, fault=False, staged_support=None, staged_control=False):
        if self.last_tick == tick:
            return
        if self.last_tick+1 != tick:
            self.invalidate()
            self.previous = self.last_slip = None
            self.pads.clear()
            self.weak = 0
        self.action_permitted = False
        self.separate_belief = staged_support is not None
        fault = fault or (self.separate_belief and not staged_support)
        t,i = map(float,loads)
        self.last_tick = tick
        self.pads = (self.pads+[(t,i)])[-3:]
        self.forecast = None
        if len(self.pads)==3:
            self.forecast = tuple(c-2*max(0.,a-b,b-c) for a,b,c in zip(*self.pads))
        fast = (self.previous is not None and
                (self.previous[0]-t >= .020 or self.previous[1]-i >= .25))
        danger = (self.forecast is not None and min(self.forecast)<=0.)
        growing = self.last_slip is not None and slip>self.last_slip+1.e-9
        self.previous, self.last_slip = (t,i),slip
        self.registration_authorized = self.image_tracking = False
        self.image_safe = bool(not fault and not growing and slip < .0065 and
                               np.isfinite([t,i,slip]).all() and min(t,i)>=.08 and t+i>=.65)
        absolute = min(t,i)>=.08 and t+i>=.80-1.e-12
        self.weak = 0 if absolute else self.weak+1
        self.hard = bool(fault or not np.isfinite([t,i,slip]).all() or slip>=.0065
                         or growing or danger or fast or not absolute)
        self.barrier = None
        if staged_control and self.separate_belief:
            self.barrier=GraspRetentionBarrier.evaluate(self.pads,not self.image_safe)
            self.hard=self.barrier.hard
            self.forecast=self.barrier.forecast
            fast=False
        self.fresh = False
        if (fault or min(t,i)<.08 or t+i<.65 or self.weak>2 or slip>=.0065
                or not np.isfinite([t,i,slip]).all() or
                (not absolute and (fast or danger or growing))):
            self.invalidate()
            self.tier = 'lost'
            if staged_control:
                self.reseed_pending=True
                self._distal_anchor = None
        elif not absolute:
            self.tier = 'weak'
            self.invalidate(keep=True)
        else:
            self.tier = 'normal'
            if self.hard and not self.binocular_support:
                self.invalidate()

    def invalidate(self, keep=False):
        self.action_permitted = False
        self.certified_tick = -100
        self.authorized = self.fresh = self.registration_authorized = False
        self.issued = -100
        self.evidence.clear()
        if not keep:
            self.reference = None

    measurement_tick: int = -1
    far_tick: int = -1
    far_debit: float = 0.
    far_reference: tuple | None = None
    snr_tick: int = -1

    def measure(self, tick, epoch, frame, audit, span):
        """Independent current-frame evidence. No writes to the optical/FK vote clocks."""
        self.far_tick = self.measurement_tick = self.snr_tick = -1
        audit['paired_measurement'] = False
        if epoch != getattr(self, '_measure_epoch', None):
            self._measure_epoch = epoch
            self._samples, self._raw_pair = [], None
        seq = frame.get('capture_id')
        images = frame.get('distal_crops')
        previous = getattr(self, '_raw_pair', None)
        if seq is None or epoch is None or not images or len(images) != 2:
            self._samples = []
            return
        # Compare the common sensor pixels, not two translated crop rectangles.
        self._raw_pair = (seq, tuple((v[0].copy(), tuple(v[4])) for v in images))
        ok = previous is not None and seq > previous[0]
        if ok:
            for (p, origin), v in zip(previous[1], images):
                x, y = int(v[4][0]-origin[0]), int(v[4][1]-origin[1])
                h, w = p.shape[-2]-abs(y), p.shape[-1]-abs(x)
                if min(w,h)<32 or np.array_equal(
                        p[...,max(0,y):max(0,y)+h,max(0,x):max(0,x)+w],
                        v[0][...,max(0,-y):max(0,-y)+h,max(0,-x):max(0,-x)+w]):
                    ok = False
                    break
        image = audit.get('image_locator_m')
        if (not ok or image is None or not self.image_tracking or not self.binocular_support
                or audit.get('staged_branch_conflict') or audit.get('tracking_paused')
                or audit.get('reset') or audit.get('retreating') or tick!=self.last_tick):
            self._samples = []
            return
        p, g, R = np.asarray(image), frame['right_fk'], frame['right_rotation']
        v = p-g
        chord = float(np.linalg.norm(v))
        ei = frame.get('locked_ei')
        if not (span and ei and np.isfinite(ei) and ei>0 and .70*span<=chord<=span+.006
                and v@frame['exit_axis']>0):
            self._samples = []
            return
        self.measurement_tick = audit['measurement_tick'] = tick
        audit['paired_measurement'] = True
        history = self._samples
        if history and history[-1][0]!=tick-1:
            history.clear()
        local = R.T@v
        history[:] = [s for s in history if 0<tick-s[0]<=10]
        # Under the local 0.30 N release ceiling, the linear cantilever
        # compliance limits transverse departures from the attached branch.
        jitter = min(.003, .0015+.30*span**3/(3.*ei))
        history.append((tick, g.copy(), local, p))
        self.far_consistent = (len(history)>=3 and all(
            np.linalg.norm(history[i][2]-history[j][2])<=jitter
            for i,j in ((-3,-2),(-3,-1),(-2,-1))))
        audit['far_consistent'] = self.far_consistent
        # Paired parallax must belong to a real FK witness of this branch.
        P = np.asarray(frame['projection'])
        ray = P[:,:,:3]@p+P[:,:,3]
        if np.any(ray[:,2]<=0.):
            self.measurement_tick = -1
            return
        uv0 = ray[:,:2]/ray[:,2:]
        self.image_jacobian = ((P[:,:2,:3]-uv0[:,:,None]*P[:,2:3,:3])/ray[:,2:,None]).reshape(4,3)
        if not audit.get('verified_local') or not audit.get('local_validated'):
            return
        for k, old_g, lp, old in reversed(history[:-1]):
            dg = g-old_g
            if dg@dg<.0006**2:
                continue
            predicted = g+R@lp
            motion = predicted-old
            fk = float(np.linalg.norm(motion))
            if (fk < .0006 or np.linalg.norm(p-predicted)>min(.0018,.75*fk)
                    or (p-old)@motion < .40*fk*fk):
                continue
            xyz = np.stack((old, predicted, p))
            rays = xyz@P[:,:,:3].transpose(0,2,1)+P[:,None,:,3]
            if np.any(rays[:,:,2]<=0.):
                continue
            uv = rays[:,:,:2]/rays[:,:,2:]
            pred, flow = uv[:,1]-uv[:,0], uv[:,2]-uv[:,0]
            n, m = np.linalg.norm(pred), np.linalg.norm(flow)
            cosine = float((pred*flow).sum()/max(1.e-15,n*m))
            sigma = max(.063,float(frame.get('sigma_image_px',0.)))
            audit.update(s_pred_px=float(n/2**.5), flow_cos=cosine, snr_witness=k)
            if n/2**.5>=max(.15,3*sigma) and cosine>=.80:
                self.snr_tick = tick
                break

    def far_response(self, tick, lag, healthy):
        """Only a submitted action and its adjacent measured FK can raise speed."""
        pending=getattr(self,'_far_response',None)
        if getattr(self,'_far_checked',None)==tick:
            return self.far_scale
        self._far_checked=tick
        self._far_response=None
        good=False
        if (pending is not None and pending[0]==tick-1 and pending[1]==self.epoch
                and healthy and self.far_tick==tick and self.measurement_tick==tick
                and self.far_consistent and not self.hard and self.image_tracking
                and lag.startup_safe and lag.last[0]==tick):
            observed=self._samples[-1][1]-pending[2]
            expected=pending[3]
            sq=float(expected@expected)
            good=bool(sq>=1.e-10 and observed@expected>=.25*sq
                      and np.linalg.norm(observed-expected)<=.00010
                      and np.linalg.norm(lag.dynamic_gap()[0])<.006)
        self.far_streak=min(4,getattr(self,'far_streak',0)+1) if good else 0
        self.far_scale=(.25,.50,1.)[self.far_streak//2]
        return self.far_scale

    def far_submitted(self,tick,grip,expected):
        if self.far_tick==tick:
            self._far_response=(tick,self.epoch,np.array(grip),np.array(expected))

    def far_permission(self, tick, fb, radial, grip):
        self.far_tick = -1
        self.renewal_reason = 'not_eligible'
        if (self.measurement_tick!=tick or not self.far_consistent or self.hard
                or not self.binocular_support or radial<=.010 or fb.blocked
                or fb.normal_ticks<2 or fb.no_probe):
            return False
        self.renewal_reason = 'continue'
        if self.far_reference is None:
            self.renewal_reason = 'new'
            self.far_reference = (tick, radial, grip.copy())
        start, initial, origin = self.far_reference
        if self.far_debit >= .00165:
            if tick<=start or radial>=initial-.0001 or np.linalg.norm(grip-origin)<.0001:
                self.renewal_reason = 'no_contraction' if radial>=initial-.0001 else 'no_motion'
                return False
            self.renewal_reason = 'measured_contraction'
            self.far_reference = (tick, radial, grip.copy())
            self.far_debit = 0.
        self.far_tick = tick
        return True

    def check_branch(self, epoch, audit, grip):
        """A stationary cluster is a veto reference only. It never casts a vote."""
        cache=getattr(self,'_branch_cache',None)
        fk=np.asarray(grip,float)
        if cache is None or cache[0]!=epoch or np.linalg.norm(cache[1]-fk)>.002:
            cache=self._branch_cache=(epoch,fk.copy(),[])
        samples=cache[2]
        if not samples or len(samples)<3:
            if self.tier!='normal' or (self.hard and not self.binocular_support) or audit.get('tracking_paused'):
                return
            hits=[np.asarray(p['corrected_m'])-fk for p in audit.get('pairs',())
                  if p.get('strong') and p.get('corrected_m') is not None and not p.get('reject')]
            if len(hits)==1 and np.isfinite(hits[0]).all():
                if samples and np.linalg.norm(samples[0]-hits[0])>.006:
                    samples.clear()
                samples.append(hits[0])
            return
        for obs in (audit.get('local_observation_m'),audit.get('image_locator_m')):
            if obs is None:
                continue
            deviation=float(np.linalg.norm((np.asarray(obs)-fk)-np.median(samples,axis=0)))
            audit['staged_branch_jump_m']=deviation
            if deviation>.018:
                audit['staged_branch_conflict']=True

    def verify(self, tick, epoch, audit, grip):
        if audit.get('staged_branch_conflict'):
            self.invalidate()
            return False
        if self.epoch != epoch:
            self.invalidate()
            self.epoch = epoch
        if (tick != self.last_tick or audit.get('tick')!=tick or self.tier!='normal'
                or audit.get('tracking_paused') or audit.get('reset') or audit.get('retreating')):
            self.invalidate(keep=self.tier=='weak')
            return False
        if self.hard and not self.binocular_support:
            self.invalidate()
            return False
        if (audit.get('flow_status')=='held_visual' and self.reference is not None
                and audit.get('retained_tick')==self.issued and 0<tick-self.issued<=6):
            # Keep elapsed time absolute. This is neither a vote nor permission.
            self.authorized=self.fresh=False
            self.certified_tick=-100
            return False
        if not self.evidence or self.evidence[-1][0]!=tick:
            self.evidence = [(n,p) for n,p in self.evidence if tick-n<=10]
            self.evidence.append((tick, np.array(grip, float)))
        baseline = max(float(np.linalg.norm(grip-v)) for _,v in self.evidence)
        audit['support_baseline_m'] = baseline
        direct = audit.get('local_observation_m')
        match = direct is not None and any(
            p.get('baseline_m',0.)>=.0006 and p.get('corrected_m')==direct
            and (not p.get('temporal') or p.get('support_frames',0)>=3)
            and not p.get('reject') for p in audit.get('pairs',()))
        self.fresh = bool(audit.get('trusted') and audit.get('verified_local')
            and audit.get('local_validated') and not audit.get('slewing')
            and audit.get('optical_age')==0 and baseline>=.0006 and match
            and ('paired_measurement' not in audit or (self.snr_tick==tick
                 and self.measurement_tick==tick and np.linalg.norm(np.asarray(direct)-
                 self._samples[-1][3])<=.003)))
        if self.fresh:
            self.reseed_pending=False
            if not self.authorized:
                self.recertifications += 1
            self.issued = tick
            self.reference = tuple(direct)
        self.authorized = bool(0<=tick-self.issued<=6 and audit.get('verified_local')
                               and audit.get('trusted') and not audit.get('slewing')
                               and (self.fresh or audit.get('continuation')))
        if not self.authorized:
            self.issued = -100
        self.certified_tick = tick if self.authorized else -100
        return self.authorized

    def localize_distal(self, tick, epoch, frame, audit):
        """A pose witness, never a new visual vote or TTL extension."""
        grip = np.asarray(frame['right_fk'])
        rotation = np.asarray(frame['right_rotation'])
        axis = np.asarray(frame['exit_axis'])
        conflict = (audit.get('staged_branch_conflict') or audit.get('retreating') or
                    audit.get('reset') or self.tier == 'lost' or not self.image_safe)
        anchor = getattr(self, '_distal_anchor', None)
        if conflict or (anchor is not None and epoch != anchor[0]):
            self._distal_anchor = anchor = None
        if conflict:
            return None
        predicted = None if anchor is None else grip + rotation @ anchor[2]
        image = audit.get('image_locator_m')
        if image is not None and not np.isfinite(image).all():
            image = None
        if self.fresh and self.authorized:
            point = np.asarray(self.reference)
            first = predicted is None
            witness = image if first else predicted
            innovation = None if witness is None else float(np.linalg.norm(point-witness))
            audit.update(mouth_innovation_m=innovation, distal_init=first)
            if innovation is not None and innovation > .008:
                audit['staged_branch_conflict'] = True
                self._distal_anchor = None
                self.invalidate()
                return None
            self._distal_anchor = (epoch, tick, rotation.T @ (point-grip))
            source = 'stereo'
        elif predicted is not None:
            point, source = predicted, 'transport'
            if image is not None and np.linalg.norm(point-image) > .008:
                audit['staged_branch_conflict'] = True
                self._distal_anchor = None
                self.invalidate()
                return None
        elif image is not None:
            point, source = np.asarray(image), 'locator_only'
        else:
            return None
        delta = point - frame['bore_center']
        audit.update(tracked_tip_m=point.tolist(), distal_geometry=source,
                     bore_radial_vector_m=(delta-axis*(axis@delta)).tolist())
        return point

    def stopped(self, fk, final_wrist, eligible):
        threshold=.00005 if self.barrier is not None else .0001
        fk=np.asarray(fk,float)
        steady = (self.last_fk is not None and self.last_fk.shape==fk.shape and
                  np.all(np.linalg.norm(fk-self.last_fk,axis=-1)<threshold))
        self.quiet = self.quiet+1 if eligible and steady and not np.any(final_wrist) else 0
        self.last_fk = fk.copy()


class BilateralResponse:
    """Window history for the existing staged grasp, probe and phase owners.

    Order: left palm, thumb and four flexors, right thumb and index. No
    simulator contacts. Predictions never grant a grasp or a visual vote.
    """
    def __init__(self, mode):
        self.mode = mode
        self.samples = []
        self.previous = self.release = None
        self.wait = self.clear = self.bad = self.steady = 0
        self.warned = self.reverify = False
        self.paid = 0.
        self.trim_start = None
        self.trim_ticks = self.recovery_ticks = self.recovered = 0
        self.recovering = self.retention_brake = False
        self.recovery_stop = self.recovery_feedback = None
        self.relief = False
        self.trim_done = False
        self.last_trim = None
        self.reserve = self.handoff = None
        self.rearm = False
        self.last_epoch = None
        self.blocked = self.no_probe = False
        self.loss = False
        self.managed=np.zeros(4,dtype=bool)
        self.review_tick = -100
        self.last_probe = -100
        self.last_move = -100
        self.last_fk = self.last_station = None
        self.last_slip = None
        self.report = {}

    normal_ticks: int = 0

    def observe(self, tick, left, right, total, slip, pull, station, fk, lag, fresh, epoch):
        loads = np.asarray((*left, *right), dtype=float)
        finite = np.isfinite(loads).all() and np.isfinite([total, slip]).all()
        contiguous = bool(self.samples and self.samples[-1][0] == tick-1 and epoch == self.last_epoch)
        if self.samples and not contiguous:
            self.samples.clear()
            self.last_fk = self.last_station = self.release = None
            self.clear = self.steady = self.bad = 0
            self.rearm = self.reverify = True
        self.last_epoch = epoch
        base = self.samples[-1][1] if contiguous else loads
        delta = loads-base
        prev = self.samples[-1][2] if contiguous else np.zeros_like(delta)
        self.loss = not finite or min(right) < .08
        bearing = base[1:6] >= .15
        falling = bearing & ((delta[1:6] < -.20) | (loads[1:6] < .15))
        palm_drop = contiguous and delta[0] < -.10 and (loads[0] < .70 or total < .90*self.samples[-1][3])
        total_drop = contiguous and total < .90*self.samples[-1][3]
        # Rate safety is causal and independent of the delayed attribution
        # of a disturbance to an executed observation step.
        floors = np.array([.20, .35])
        r = loads[-2:]
        forecast = r + 2*np.minimum(0.,np.minimum(prev[-2:],delta[-2:]))
        peril = bool(self.loss or np.any(forecast < floors) or sum(forecast)<.80)
        falling_right = delta[-2:] < -np.maximum(.05,.25*(base[-2:]-floors))
        right_drop = bool(np.any(falling_right & (r < (.40,.80))) or peril)
        growth = contiguous and slip > self.last_slip+.00015
        self.last_slip = slip
        release_ok = False
        if self.release is not None and contiguous:
            stamp, request = self.release
            if stamp == tick-1 and self.last_fk is not None:
                measured_left = np.asarray(fk[0])-self.last_fk[0]
                release_ok = bool(measured_left@request > .20*(request@request))
        self.release = None
        bound = (pull or {}).get('pull_upper_n')
        identified = bool(bound is not None and np.isfinite(bound) and 0. <= bound <= .30
                          and pull.get('surface_bound',False))
        collapse = bool(np.any(bearing & (loads[1:6]<.15)))
        sustained = bool(np.any(falling & (prev[1:6] < -.20)))
        anchor = bool(sum(loads[1:6]>=.15)>=2 and loads[0]>=.35 and total>=4.5)
        redistribution = bool(falling.any() and release_ok and identified and anchor
            and sum(loads[:2])>=3.5 and not (growth or total_drop or palm_drop or collapse or sustained))
        # A supported high-load shock earns only a next-sample review.
        # The shock itself remains a stop and a second drop cancels review.
        review = bool(total_drop and total>=.88*self.samples[-1][3] and
            np.min(delta[1:6])>=-.80 and total>=5.2 and sum(loads[:2])>=4.5
            and anchor and release_ok and identified and not any(
                (collapse,sustained,growth,palm_drop,right_drop)))
        reviewing = contiguous and self.review_tick==tick-1
        self.review_tick = tick if review else -100
        reviewed = bool(reviewing and anchor and identified
                        and not growth and not right_drop and not falling.any()
                        and total>=self.samples[-1][3] and np.all(delta[1:6][bearing]>=-.05))
        self.left_drop = bool(palm_drop or total_drop or collapse or
                              (falling.any() and not redistribution))
        # Missing tension prevents probing/feeding at _feed_safety. Do not
        # infer a direction or erase a PD fit from a missing sample.
        post_step = 0 < tick-self.last_probe <= 3
        missing_after_step = post_step and (bound is None or not np.isfinite(bound))
        support_loss = total<4. or loads[0]<.35 or sum(loads[1:6]>=.15)<2
        if self.mode in ('E','F') and contiguous and (support_loss or missing_after_step):
            self.left_drop = True
        self.bad = self.bad+1 if self.left_drop or right_drop else 0
        self.steady = self.steady+1 if (not self.bad and not self.loss and not growth and
            total >= 4.5 and left[0] >= .35 and sum(v>=.15 for v in left[1:])>=2) else 0
        self.samples = (self.samples+[(tick, loads, delta, total)])[-4:]
        self.delta = delta
        self.loads = loads
        self.hold_digit = falling
        self.slip_growth = growth
        prior = self.last_trim
        if prior is not None:
            if tick != prior[0]+1 or right[0] <= prior[1]+.005:
                self.trim_done = True
            self.last_trim = None
        upper = None if not pull else pull.get('pull_upper_n')
        model = None if not pull else pull.get('model_error_n')
        geometric = None if upper is None or model is None else max(0., upper-model)
        station_delta = None
        if station is not None:
            station = np.asarray(station, float)
            if self.last_station is not None and station.shape == self.last_station.shape:
                station_delta = (station-self.last_station).tolist()
        self.last_station = station
        fk = np.asarray(fk, float)
        measured = None if self.last_fk is None else (fk-self.last_fk).tolist()
        self.last_fk = fk.copy()
        # Sample the *actual* previous submission, including recovery fingers.
        recent = 0 < tick-self.last_probe <= 3
        lagged = recent and (not np.isfinite(lag) or lag >= .006)
        anomaly = bool(self.bad or growth or lagged or self.loss or
                       (reviewing and not reviewed))
        if self.mode in ('C','D','E','F'):
            if self.mode == 'D':
                anomaly = bool(recent and (self.left_drop or right_drop or lagged))
            if anomaly:
                self.clear = 0
                self.warned = True
            elif self.warned:
                self.clear += 1
                if self.clear >= (1 if reviewed else 2 if self.wait>=2 else 1):
                    self.warned = False
                    self.wait = 0
            if self.warned:
                self.wait = min(self.wait+1, 4)
            if self.wait >= 4 or self.loss or (fresh and (self.warned or peril)):
                self.reverify = True
            if fresh and self.steady>=2 and not self.warned and not peril:
                self.reverify = False
        self.blocked = self.warned or self.loss
        self.no_probe = self.mode=='F' and (right[0]<.30 or right[0]<.25*right[1])
        if self.mode=='F':
            # Recovery owns the wrists until two *measured* safe returns.
            # Neither an epoch change nor a successful trim refunds any ticks.
            self.retention_brake=GraspRetentionBarrier.evaluate(
                [sample[1][-2:] for sample in self.samples[-3:]]).hard
            if self.no_probe and right[0]>=.15 and not self.loss and slip==0.:
                self.recovering=True
                self.trim_done=True
            if self.recovering:
                if self.recovery_feedback:
                    at,channel,th,ix=self.recovery_feedback
                    self.recovery_feedback=None
                    if at!=tick-1 or not contiguous:
                        self.recovery_stop='feedback_gap'
                    elif self.loss or growth or slip!=0. or loads[0]>=12. or self.retention_brake:
                        self.recovery_stop='unsafe_feedback'
                    elif channel=='index':
                        if right[1]>=ix or right[0]<th-.005:
                            self.recovery_stop='balance_no_gain'
                    elif right[0]<=th+.005 or right[1]>min(1.55,max(.85,right[0]+.70)):
                        self.recovery_stop='opposition_no_gain'
                healthy=(not self.loss and not self.retention_brake and not growth and slip==0.
                         and right[0]>=.35 and right[0]>=.25*right[1] and .35<=loads[0]<12.)
                self.recovered=(self.recovered+1 if contiguous else 1) if healthy else 0
                if self.recovered>=2:
                    self.recovering=False
                    self.recovery_stop=None
                else:
                    self.blocked=True
        normal = (identified and not peril and not self.loss and not growth and not self.bad and not lagged
                  and upper is not None and 0<=upper<=.30 and total>=4.5
                  and np.count_nonzero(loads[1:6]>=.15)>=2)
        self.normal_ticks = (1+min(2,self.normal_ticks) if contiguous else 1) if normal else 0
        labels = []
        for j,(f,d,p) in enumerate(zip(loads, delta, prev)):
            threshold = (.10,.08,.20,.20,.20,.20,.05,.20)[j]
            floor = (.35,.15,.15,.15,.15,.15,.20,.35)[j]
            if j>=6 and f<.08:
                label='real_loss'
            elif j<6 and j>0 and f<.15 and base[j]<.15:
                label='unloaded'
            elif f < floor or f+2*min(0.,d)<floor:
                label='imminent_loss'
            elif p < -threshold and d > threshold:
                label='rebound'
            elif d < -threshold:
                label='sustained_unload' if p < -threshold else 'local_unload'
            else:
                label='stable'
            labels.append(label)
        self.report = dict(mode=self.mode, tick=tick, loads_n=loads.tolist(), rates_n=delta.tolist(),
            left_release_confirmed=release_ok, redistribution=redistribution, load_forecast_n=forecast.tolist(),
            shock=bool(total_drop), recheck=review, review_passed=reviewed, bearing_collapse=collapse, missing_after_step=bool(missing_after_step),
            channels=labels, total_n=total, left_drop=self.left_drop, weak_drop=bool(right_drop),
            slip_m=slip, dynamic_lag_rad=lag, post_probe=recent, settle=self.wait,
            pull_upper_n=upper, imbalance_margin_n=model, geometric_upper_n=geometric,
            cop_m=None if station is None else station.tolist(), cop_delta_m=station_delta,
            last_commit=self.previous, measured_delta_m=measured, needs_fresh=self.reverify,
            physical_loss=self.loss, probe_floor_block=self.no_probe)
        if self.loss:
            self.rearm = True
        return self.report

    def view(self, arb, recovery, auth, submitted, failed):
        """Labels for audit only. Transitions are owned by the existing arbiter."""
        if failed or self.loss or arb.level==0:
            return 'HARD_FAILURE'
        if arb.level==1 or recovery.exclusive or recovery.post_active or self.wait>3 or self.report.get('trim'):
            return 'GRIP_RECOVERY'
        if self.warned or self.no_probe:
            return 'LOAD_WARNING'
        if arb.level==3 or submitted=='LEFT_RELEASE':
            return 'TENSION_RELIEF'
        if submitted=='PAIRED_FEED':
            return 'FEED'
        if arb.level==2 or not auth.authorized or self.reverify:
            return 'VISUAL_RECOVERY'
        return 'ALIGNMENT' if submitted else 'STABLE'


class ProbeHeadingMemory:
    """One causal event per committed probe. Only observed motion identifies gain."""
    def __init__(self):
        self.confirmed = self.confirmed_source = None
        self.confirmed_release = None
        self.pending = self.heading = None
        self.adverse = []
        self.brakes = []
        self.last_tick = -1
        self.loads = None
        self.epoch = None

    def _expire(self, tick, epoch):
        if self.epoch!=epoch:
            self.heading=self.confirmed=self.pending=None
            self.confirmed_source=self.confirmed_release=None
            self.brakes=[]
            self.epoch=epoch
        self.brakes=[e for e in self.brakes if tick-e[0]<=24]
        self.adverse=[e for e in self.adverse if tick-e[0]<=24]

    @property
    def brake_vectors(self):
        return np.asarray([d for _,d in self.brakes],float).reshape(-1,3)

    def brake_costs(self, directions):
        return (np.maximum(0.,directions@self.brake_vectors.T)**2).sum(axis=1)

    def _close(self):
        event = self.pending
        self.pending = None
        if event is None:
            return
        self.confirmed=self.confirmed_source=self.confirmed_release=None
        loss = event['pre']-event['last']
        flags = self._peril(event['pre'], event['last'])
        if np.any(flags):
            self.heading = None
            travel = event['travel']
            # Without measurable excitation we retain a cost, never a
            # fabricated directional force slope.
            self.adverse.append((event['source'],event['direction'],
                np.where(flags,event['peak_loss']/travel,0.) if travel>1.e-5 else np.zeros(2)))
        elif event.get('braked') or not self._steady(event):
            if event.get('braked'):
                self.heading=None
            if np.any(loss>.05):
                self.adverse.append((event['source'],event['direction'],np.zeros(2)))
        else:
            self.heading = event['direction']
            if (event.get('tick',-1)==event['source']+3 and event['travel']>1.e-5
                    and loss[0]<=0. and event.get('drawdown',0.)<=.05):
                self.confirmed=event['tick']
                self.confirmed_source=event['source']
                self.confirmed_release=event.get('release')
                self.confirmed_heading=event['direction'].copy()

    @staticmethod
    def _steady(event):
        # The higher-loaded index has a different stationary noise floor.
        # Never apply that allowance to the weak thumb or to the brake.
        budget=min(.15,max(.12,.25*(event['pre'][1]-.80)))
        loss=event['peak_loss']
        return (loss[0]<=.05 and loss[1]<=budget and event['pre'][1]-loss[1]>=.80)

    def brake_conflict(self, heading):
        # Both stamps denote actual submissions, never the end of a dwell.
        source=getattr(self,'confirmed_source',None)
        for tick,d in self.brakes:
            dot=float(d@heading)
            if dot>=.97 or (dot>.70 and (source is None or tick>=source)):
                return True
        return False

    def extension_clear(self, headings):
        # Costs remain in ranking. Exempt only remote, older, unidentified
        # responses. A measured loss slope still blocks every positive overlap.
        allow=np.ones(len(headings),dtype=bool)
        source=getattr(self,'confirmed_source',None)
        for tick,d,gain in self.adverse:
            stale=source is not None and tick<source and not np.any(gain)
            allow &= headings@d <= (.70 if stale else 0.)
        return allow

    def can_extend(self,tick):
        stamp=getattr(self,'confirmed',None)
        if (stamp is None or not 0<=tick-stamp<=4 or self.heading is None
                or self.confirmed_heading@self.heading<.996 or self.loads is None
                or self.brake_conflict(self.heading)
                or not (self.loads[0]>=.45 and self.loads[1]>=.80)):
            return False
        current=self.pending
        if current is None:
            return tick-stamp<=3
        # A continuation must be observed on the very next window. It
        # cannot generate another ticket, or survive a pause/epoch change.
        return bool(current.get('extension',False) and current.get('tick')==tick
            and current['source']==tick-1 and current['travel']>1.e-5
            and current['direction']@self.confirmed_heading>=.996
            and current.get('drawdown',0.)<=.05 and self._steady(current)
            and self.loads[0]-current['pre'][0]>=.05)

    @staticmethod
    def _peril(pre,post):
        return ((pre-post>np.maximum(.05,.25*(pre-(.20,.35)))) & (post<(.40,.80)))

    def submitted(self, tick, displacement, loads, *, fk=None, epoch=None, extension=False, left=None):
        d = np.asarray(displacement, dtype=float)
        length = float(np.linalg.norm(d))
        if length<=1.e-9 or not np.isfinite(length) or not np.isfinite(loads).all():
            return
        # Only the final, certified, actually submitted stroke may earn
        # one additional response window. Never promote a proposed plan.
        self._expire(tick,epoch)
        if self.pending is not None and tick<=self.pending['source']:
            return
        ticket=bool(extension and self.pending is None and self.epoch==epoch
                    and length>.000175001 and self.can_extend(tick)
                    and self.confirmed_heading@(d/length)>=.996)
        self._close()
        release=None
        if left is not None:
            ray=np.asarray(left,float)
            norm=float(np.linalg.norm(ray))
            if np.isfinite(norm) and norm>1.e-9:
                release=ray/norm
        self.loads = pre = np.array(loads,dtype=float)
        self.pending = dict(source=tick, direction=d/length, pre=pre, last=pre, peak=pre,
            peak_loss=np.zeros(2), submitted=length, travel=0.,extension=ticket,release=release,
            fk=None if fk is None else np.asarray(fk,float).copy())

    def observe(self, tick, loads, *, fk=None, epoch=None, brake=False):
        self._expire(tick,epoch)
        ev = self.pending
        self.loads = np.asarray(loads,float)
        if ev is None or ev['source']>=tick:
            return None
        t = ev['source']
        age = tick-t
        if (age>3 or tick!=ev.get('tick',t)+1 or epoch!=self.epoch or
                not np.isfinite(self.loads).all()):
            self.confirmed = self.heading = self.pending = None
            self.confirmed_source=self.confirmed_release=None
            return dict(source=t,status='missing_feedback',version=232)
        d = ev['direction']
        if fk is not None and ev['fk'] is not None:
            excursion = float((np.asarray(fk)-ev['fk'])@d)
            ev['travel'] = max(ev['travel'], min(ev['submitted'],excursion))
        pre = ev['pre']
        ev['peak'] = np.maximum(ev['peak'],self.loads)
        # A trough after a peak can prevent escalation without condemning
        # the short-stroke heading or changing the Class-K loss estimate.
        ev['drawdown']=max(ev.get('drawdown',0.),float(ev['peak'][0]-self.loads[0]))
        ev['peak_loss'] = np.maximum(ev['peak_loss'],pre-self.loads)
        ev['tick'],ev['last']=tick,self.loads
        if (not ev.get('braked') and
                (brake or self.loads[0]<.25 or np.max(ev['peak_loss'])>.20)):
            ev['braked']=True
            self.confirmed=self.confirmed_source=self.confirmed_release=None
            self.brakes.append((t,d))
        peril = bool(np.any(self._peril(pre,self.loads)))
        self.heading = None if peril or ev.get('braked') else d
        closed = age==3 or min(self.loads)<.08
        if closed:
            self._close()
        self.last_tick = tick
        return dict(version=232,source=t,age=age,heading=d.tolist(),pre_n=pre.tolist(),
            peak_n=ev['peak'].tolist(),delta_n=(self.loads-pre).tolist(),measured_m=ev['travel'],
            submitted_m=ev['submitted'],weak_digit=int(np.argmin(pre)),candidate=peril,
            veto=closed and peril, cones=len(self.adverse),braked=bool(ev.get('braked')),
            brake_count=len(self.brakes),thumb_drawdown_n=ev['drawdown'],
            confirmed_source=getattr(self,'confirmed_source',None))

    def risk_record(self):
        return [dict(source=t,heading=d.tolist(),gain_n_m=g.tolist()) for t,d,g in self.adverse]

    def costs(self, directions, stroke=None):
        if not self.adverse:
            return np.zeros(len(directions))
        dot = directions @ np.asarray([d for _,d,_ in self.adverse]).T
        positive = np.maximum(0.,dot)
        cost = (positive + (np.maximum(0.,dot-np.sqrt(.5))/(1.-np.sqrt(.5)))**2).sum(axis=1)
        if stroke is None or self.loads is None:
            return cost
        margin = .25*np.maximum(0.,self.loads-(.20,.35))
        gain = np.asarray([g for _,_,g in self.adverse])
        loss = np.asarray(stroke).reshape(-1,1,1)*gain
        # cos(min(25 deg, acos(margin / projected loss))). A ratio
        # >= 1 means there is no identified breach, including at dot=1.
        cutoff = np.maximum(np.cos(np.deg2rad(25.)),margin/np.maximum(loss,1.e-12))
        unsafe = np.any((loss>margin)&(dot[:,:,None]>=cutoff-1.e-12),axis=(1,2))
        return np.where(unsafe,np.inf,cost)


@dataclass
class ProbePreload:
    """A finite, in-place precondition for a new observation, never a wrap reset."""
    start: int = -1
    previous: int = -1
    paid: float = 0.
    above: int = 0
    prior: float | None = None
    slip: float = 0.
    reason: str = 'idle'
    ended: bool = False

    joint: int = 0
    last_force: float | None = None

    episodes: int = 0
    active_ticks: int = 0
    handed_off: bool = False
    handoff_pending: bool = False

    def sync_recruitment(self, left):
        if self.handoff_pending and not left.probe_slot:
            self.handoff_pending=False
            self.handed_off=left.probe_status=='probe_restored' and left.probe_votes>=2
            self.reason=left.probe_status
            self.ended=left.failed

    def finish(self, reason):
        self.reason=reason
        self.start=-1
        self.prior=self.last_force=None
        self.joint=0
        self.ended=reason not in ('confirmed','no_executable_flexor')
        return 0.

    def observe(self, tick, total, digits):
        if tick==self.previous:
            return
        bearing=np.count_nonzero(np.asarray(digits)>=.15)
        self.above = (min(2,1+int(self.previous==tick-1 and self.above>0))
                      if total>=4.5 and bearing>=2 else 0)
        self.previous=tick
        if self.start>=0:
            if tick-self.start>=8 or self.active_ticks>=16:
                self.finish('limit')
            else:
                self.active_ticks+=1
                if self.above>=2:
                    self.finish('confirmed')

    def request(self, tick, total, palm, digits, slip, drive, measured, upper, safe):
        loads=np.asarray(digits,float)
        self.observe(tick,total,loads)
        if self.ended or self.above>=2:
            return 0.
        if (not safe or not np.isfinite([total,palm,slip,*drive,*measured,*upper,*loads]).all()
                or not (.35<=palm<12. and total>=4. and 0.<=slip<.0065)
                or (self.prior is not None and slip>self.slip+1.e-9)):
            return self.finish('support_change') if self.start>=0 else 0.
        if total>=4.5 and sum(loads>=.15)>=2:
            self.reason='confirm'
            return 0.
        if self.paid>=.004-1.e-12 or (self.start<0 and (self.episodes>=3 or self.active_ticks>=16)):
            return self.finish('limit')
        if self.prior is not None and total<=self.prior and loads[self.joint-1]<=self.last_force:
            return self.finish('no_gain')

        # Check target room before opening an episode. A temporarily
        # loaded finger may become eligible after a later support dip.
        saturated=True
        for j in range(2,6):
            saturated &= upper[j]-drive[j]<=1.e-6
            room=upper[j]-max(drive[j],measured[j])
            lead=drive[j]-measured[j]
            if loads[j-1]<.15 and room>1.e-6 and lead<.002:
                if self.start<0:
                    self.start=tick
                    self.episodes+=1
                    self.active_ticks+=1
                self.joint=j
                self.prior,self.slip,self.reason=total,slip,'trim'
                self.last_force=float(loads[j-1])
                return min(.0008,.004-self.paid,room,.002-lead)
        if saturated:
            return self.finish('no_executable_flexor')
        self.reason='waiting_for_room'
        return 0.

    def handoff(self, left, digits, drive, upper):
        if self.reason!='no_executable_flexor' or self.handed_off or self.handoff_pending:
            return False
        self.handoff_pending=left.recruit_unloaded(digits,drive,upper)
        if not self.handoff_pending:
            self.reason=left.probe_status
        return self.handoff_pending


class UpstreamGraspRecovery:
    """Per-episode Stage D state. A retry never changes the parent stage clock."""
    limits = {'power': 24, 'terminal': 72, 'lift': 48}

    def __init__(self):
        self.used = dict.fromkeys(self.limits, 0)
        self.history = []
        self.obs = {}
        self.tick = -1
        self.tier = self.repinch = self.power_attempts = 0
        self.drop = False
        self.long_deadline = False
        self.attempt = 1
        self.running = None
        self.recent_arcs = []
        self.template = []
        self.template_stamp = None
        self.last_arc = -100
        self.view_reason = 'not_seen'
        self.travel = 0.
        self.direction = None
        self.offset = np.zeros(3)
        self.solo = self.missed = 0
        self.previous_contact = None
        self.lift_travel = self.lift_loss_s = 0.
        self.lift_prev = None
        self.extension = self.recovered = 0
        self.scale = 1.
        self.speed_phase = 0
        self.recent = []
        self.detail = {}
        self.micro = None
        self.source = None
        self.exhausted = None

    def begin(self, tick, drives):
        self.tick, self.drive = tick, np.array(drives, copy=True)
        self.detail = {}
        self.micro = self.source = self.exhausted = None
        self.charged = False
        self.tier = 0

    def charge(self, skill, reason):
        if self.charged:
            return self.exhausted is None
        self.charged = True
        self.running = skill
        self.detail['primitive'] = reason
        if self.used[skill] >= self.limits[skill] or sum(self.used.values()) >= 144:
            self.exhausted = skill + '_recovery_budget'
            return False
        self.used[skill] += 1
        return True

    def power(self, gap, lead, loads, opposed, left_n, locked, visual_offset=None):
        """High recall only reduces lead. Require independent support for a local re-pinch."""
        f = np.asarray(loads, dtype=float)
        m = min(f)
        h = self.history
        if h and h[-1][0] != self.tick - 1:
            h.clear()
        shrink = h[-4][1] - gap if len(h) >= 4 else 0.
        passive = (not locked and not opposed and gap < .0182 and shrink >= .00004
                   and min(lead) >= .006 and m < 1.25)
        steep = len(h) >= 2 and min(h[-2][2]-f) >= .20 and m < .65
        drift = (len(h) >= 2 and visual_offset is not None and h[-2][3] is not None
                 and h[-1][3] is not None and visual_offset > h[-1][3] > h[-2][3]
                 and visual_offset - h[-2][3] >= .001)
        h.append((self.tick, gap, f.copy(), visual_offset))
        del h[:-4]
        supported = m >= .10 or (opposed and left_n >= .65)
        capture = .010 <= gap <= .024 and (m >= .10 or
                    (visual_offset is not None and visual_offset <= .005))
        self.drop = bool(steep or m < .15 or drift)
        if locked or not supported or not capture or m >= 1.10 and not drift:
            self.repinch = 0
        elif not self.repinch and self.drop and self.power_attempts < 2:
            self.repinch = 12
            self.power_attempts += 1
        self.tier = 1 if passive else 0
        if self.repinch and self.charge('power', 'local_repinch'):
            self.repinch -= 1
            self.tier = 2
        self.detail.update(power_tier=self.tier, capture=bool(capture), supported=bool(supported),
                           drop=self.drop, attempts=self.power_attempts)
        return self.tier

    def power_target(self, requested, measured, loads, upper):
        q = requested.copy()
        drive = self.drive[1,1:3]
        if self.tier == 1:
            # Bleed only a positive lead above measured flexion. A low digit
            # keeps its preload. No flexion reversal through the measured pose.
            floor = np.minimum(drive, measured[1:3])
            # Limit excess *over* the supported operating band. A load
            # under 1.10 N must not strand the existing force regulator.
            excess = np.clip((np.asarray(loads)-1.10)*.001,0.,.00025)
            hold = np.maximum(floor, drive-excess)
            normal = np.minimum(requested[1:3],drive+.00035)
            hold = np.where(np.asarray(loads)<1.10,
                            np.maximum(drive,np.minimum(normal,measured[1:3]+[.010,.012])),hold)
            q[1:3] = np.where(np.asarray(loads) > 2.15, q[1:3], hold)
        elif self.tier == 2:
            delta = np.clip((1.20-np.asarray(loads))*.0012, 0., .001)
            # A second attempt biases opposition instead of repeating the squeeze.
            if self.power_attempts == 2:
                q[0] = self.drive[1,0] + np.clip((loads[1]-loads[0])*.0007,-.001,.001)
            close = np.maximum(drive, np.minimum(np.minimum(upper, measured[1:3]+[.010,.012]),drive+delta))
            q[1:3] = np.where(np.asarray(loads) < 1.1,close,np.minimum(drive,q[1:3]))
        return q

    @staticmethod
    def left_guard(requested, previous, total, braking):
        if braking or total < 1.5:
            return requested
        return np.maximum(requested, previous-.002)

    @staticmethod
    def match_flank(reference, xyz, ids):
        """Check a connected gravity-side flank against a measured pre-occlusion arc.
        A flank only licenses guarded tactile approach, never a material vote.
        """
        if reference is None or len(xyz)<4:
            return False
        base, group = reference
        if len(base)<4:
            return False
        # Four locally ordered samples in each eye-fused curve. Match distance
        # independently of network sampling density. Never bridge a segment end.
        a = np.asarray(xyz, float)
        ids = np.asarray(ids)
        group = np.asarray(group)
        order = np.arange(len(a)-3)[:,None] + np.arange(4)
        part = a[order]
        z = part[:,:,2]
        drop = z[:,0]-z[:,-1]
        ok = ((drop>=.012) & (np.max(np.diff(z,axis=1),axis=1)<=.003)
              & (np.max(np.linalg.norm(np.diff(part,axis=1),axis=-1),axis=1)<.036)
              & (ids[order]==ids[order[:,0],None]).all(axis=1))
        if not ok.any():
            return False
        part = part[ok]
        d2 = np.sum((part[:,:,None,:]-base[None,None,:,:])**2,axis=-1)
        j = d2.argmin(axis=2)
        err = part-base[j]
        return bool(np.any((np.diff(j,axis=1)>=0).all(axis=1)
                           & (j[:,-1]-j[:,0]>=2)
                           & (group[j]==group[j[:,0],None]).all(axis=1)
                           & (np.linalg.norm(err,axis=2).max(axis=1)<=.022)
                           & (np.linalg.norm(err.mean(axis=1),axis=1)<=.016)
                           & (np.linalg.norm(err-err.mean(axis=1,keepdims=True),axis=2).max(axis=1)<=.012)))

    def remember(self, tick, xyz, ids, lock):
        """Keep a short rolling history separate from the pinned pre-ingress template."""
        if lock is not None and self.template_stamp != lock[0]:
            stamp = round(lock[0]*60)
            self.template_stamp = lock[0]
            self.template = [(points,labels) for k,points,labels in self.recent_arcs
                             if k<tick and 0 <= stamp-k <= 10][-3:]
            self.last_arc = -100
            self.obs.pop('terminal',None)
        # An updated three-frame optical lock may arrive many windows after
        # the first lock. Never let a new frame vote for its own template.
        if not self.recent_arcs or tick>self.recent_arcs[-1][0]:
            self.recent_arcs.append((tick,xyz.copy(),np.asarray(ids).copy()))
            del self.recent_arcs[:-11]

    def confirm_flank(self,tick,xyz,ids,point,anchor,span,*,free_tail=None):
        # The planning station is a requested grasp, not a second contact.
        # Before contact, the hanging branch can move inside the free tail.
        # This evidence cannot change either registered station or tension cap.
        self.view_reason = 'unreachable'
        chord = float(np.linalg.norm(point-anchor))
        reach = span if free_tail is None else free_tail
        if not (0 < span <= reach and point[2]<anchor[2] and chord <= reach+.012):
            self.last_arc = -100
            self.obs.pop('terminal',None)
            return
        corridor = chord > span+.012
        if corridor and (self.template_stamp is None or len(self.template)<2):
            self.last_arc = -100
            return
        self.view_reason = 'no_current_flank'
        if not any(self.match_flank(b,xyz,ids) for b in self.template):
            return
        self.view_reason = 'free_tail_flank' if corridor else 'flank'
        if 0 < tick-self.last_arc <= 8:
            self.obs['terminal'] = tick,'guarded_arc',np.zeros(3),anchor.copy(),point.copy()
        self.last_arc = tick

    def observe(self, kind, tick, xyz, ids, point, tangent=None, anchor=None, span=None):
        """Associate measured points only. Retained FK points are never visual votes."""
        if point is None or len(xyz) < 3:
            return
        delta = np.asarray(xyz)-point
        dist = np.linalg.norm(delta,axis=1)
        j = int(np.argmin(dist))
        if not np.isfinite(dist[j]) or dist[j] > (.009 if kind=='power' else .022):
            return
        same = (np.asarray(ids)==ids[j]) & (dist < .045)
        if np.count_nonzero(same) < 3:
            return
        local = delta[same]
        if kind == 'power':
            self.obs[kind] = (tick,float(dist[j]))
            return
        if anchor is None or span is None or span <= 0 or np.linalg.norm(point-anchor)>span+.012:
            return
        # Hanging segment: constrain the local line and its gravity direction,
        # allowing a short occlusion from a visible flank on the same branch.
        t = np.asarray(tangent)
        along = local @ t
        transverse = local - along[:,None]*t
        good = np.linalg.norm(transverse,axis=1) <= .012
        if good.sum()<3 or np.ptp(along[good])<.006:
            return
        a, b = np.min(along[good]), np.max(along[good])
        corr = np.median(transverse[good],axis=0)
        if a<=.005 and b>=-.005 and np.linalg.norm(corr)<=.008:
            mode = 'stereo'
        elif (point[2]<anchor[2] and abs(t[2])>.50 and max(a,-b)<=.020
              and np.linalg.norm(corr)<=.010):
            mode = 'hanging_flank'
        else:
            return
        self.obs[kind] = tick, mode, corr, anchor.copy(), point.copy()

    def fresh(self, anchor, point):
        record = self.obs.get('terminal')
        if record is None or point is None:
            return None
        tick, mode, corr, origin, seed = record
        if (not 0 <= self.tick-tick <= 16 or np.linalg.norm(origin-anchor)>.005
                or np.linalg.norm(seed-point)>.012):
            return None
        return mode

    def index_target(self, proposed, measured, loads):
        """Final drive owner. Never integrate against the release floor."""
        t, i = loads
        d = self.drive[1]
        q = proposed.copy()
        if i >= 2.6:
            q[2] = min(q[2],d[2])
        if i >= 4.5:
            bleed = float(np.clip(.001+.0005*(i-4.5),.001,.006))
            q[2] = min(q[2],d[2]-bleed,measured[2]-.001)
            q[2] = max(q[2],d[2]-.008)
            if .14 <= t < .25:
                q[1] = max(q[1],min(d[1]+.001,measured[1]+.012))
            self.detail['bleed'] = 'bilateral' if t>=.14 else 'single'
        q[1] = min(.312,q[1])
        return q

    def terminal(self, loads, fresh, axis, age, ready, left_support, *, measured_index=.80):
        """One search direction per attempt. Stop on bilateral contact or loss of support."""
        t, i = loads
        self.long_deadline |= max(loads)>=.45
        self.detail.update(fresh=fresh, attempt=self.attempt, contact_deadline=self.long_deadline)
        if min(loads)>=.14:
            self.solo = 0
            if max(loads)>6.5:
                self.charge('terminal','equalize')
            return
        if age < .36 or not left_support:
            return
        solo = max(loads)>=.14
        self.solo = self.solo+1 if solo else 0
        if solo:
            self.previous_contact = -1 if i>t else 1
        # One pad often contacts 30-40 ticks before the other is even
        # in reach. Never spend K2 or K3 on the unloaded ingress stroke.
        if self.attempt==1 and measured_index<.735 and i<2.60:
            return
        # No lateral sweep on an ordinary K1 ingress. The contact-triggered
        # bleed remains active independently of the trajectory search.
        if self.attempt==1 and not solo and measured_index<.795:
            return
        if self.attempt == 1 and (self.solo>=5 or age>=1.16):
            if fresh is None and not solo:
                return
            self.attempt = 2
            self.direction = axis * (self.previous_contact or 1)
            if fresh is not None and not solo:
                corr = self.obs['terminal'][2]
                self.direction = axis * (1 if corr@axis>=0. else -1)
            self.travel = 0.
            self.missed = 0
        if self.attempt < 2:
            return
        if not self.charge('terminal','corridor' if self.attempt==2 else 'opposite_offset'):
            return
        self.missed += 1
        if self.attempt==2 and (self.missed>36 or self.travel>=.00399):
            if self.previous_contact is None:
                return
            self.attempt = 3
            # Bias away from the old sweep and toward the last loaded pad.
            previous = self.direction
            self.direction = axis*self.previous_contact
            if self.direction @ previous > 0.:
                self.direction = -self.direction
            self.travel = self.missed = 0
        if self.attempt==3 and self.missed>36:
            self.exhausted = 'terminal_attempts_exhausted'
            return
        if max(loads)>=2.6 or not ready or (not solo and fresh is None):
            return
        room = min(.00035,.004-self.travel)
        if room > 1.e-6:
            self.micro = room*self.direction
            self.source = 'terminal'

    def on_lift(self, loads, ready, moving, axis, left_ok):
        t, i = loads
        f = np.array(loads)
        pred = f if self.lift_prev is None else f+2*np.minimum(f-self.lift_prev,0.)
        self.lift_prev = f
        margin = min(t/.12,i/.12,sum(loads)/.45,6.5/max(max(loads),1.e-6))
        self.recent = (self.recent+[margin])[-4:]
        self.scale = 1.
        if not ready:
            self.speed_phase = self.recovered = 0
            if not self.charge('lift','settle'):
                return
            n = self.used['lift']
            if n>36:
                if len(self.recent)<4 or min(np.diff(self.recent))<0 or self.recent[-1]<=self.recent[0]:
                    self.exhausted = 'lift_no_progress'
                    return
                self.extension += 1
            if n>=9 and t<.12 and .35<=i<=2.6 and left_ok:
                room = min(.00035,.002-self.lift_travel)
                if room>1.e-6:
                    self.micro = axis*room
                    self.source = 'lift'
            return
        if self.used['lift']:
            self.recovered += 1
            self.speed_phase = min(6,self.speed_phase+1)
            self.scale = (.25 if self.speed_phase<=2 else .5 if self.speed_phase<=4 else 1.)
        if moving and (min(pred)<.08 or sum(pred)<.45):
            self.scale = .25
        elif moving and (min(pred)<.15 or sum(pred)<.60):
            self.scale = min(self.scale,.5)
        self.detail['speed'] = self.scale

    def finish(self, reason, distance):
        if reason is None and self.micro is not None:
            if self.source=='terminal':
                self.offset += self.micro
                self.travel += distance
            else:
                self.lift_travel += distance
        self.detail.update(used=dict(self.used), reject=reason, executed_m=distance if not reason else 0.,
                           attempt_m=self.travel, lift_m=self.lift_travel)
