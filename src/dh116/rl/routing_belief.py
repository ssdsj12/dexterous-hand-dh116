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
        return max(0., self.right_s-max(self.station_interval[1], self.registered_s))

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
            stereo_fragment=fragment,
            gap_m=float(gap), chord_m=chord, arc_interval_m=[arc,upper], path_m=path,
            registered_span_m=float(length), visible=int(valid.sum()), absolute_m=float(absolute),
            visible_total=int(visible_ids.size), unreachable=int((~reach).sum()),
            terminal_m=None if terminal is None else float(terminal))
        return self.observe(station,gap,chord=chord,arc=arc,supported=supported,
            absolute=absolute,right=right,path=path,visible=evidence,terminal_ok=absolute_ok)

    def observe(self, station, gap, *, chord, arc, supported, absolute, right, path=None,
                visible=True, terminal_ok=True):
        """A chord cannot detect a common station shift. Keep an immutable hand reference."""
        last = self.filtered_s
        self.observed_s = float(station) if np.isfinite(station) else None
        self.path_m = path
        length = self.right_s-self.registered_s
        self.contradiction = path is not None and path > length+.003
        self.geometry_reasons = tuple(k for k,ok in (
            ('visible_span',visible), ('fk_chord',chord <= length+.003),
            ('arc_short',chord-.001 <= arc), ('arc_long',arc <= length+.008),
            ('peg_path',not self.contradiction)) if not ok)
        tests = dict(
            continuous=(gap <= .006 and abs(station-last) <= .008 and
                        (self._previous is None or abs(station-self._previous) <= .003)),
            geometry=not self.geometry_reasons,
            contact=supported,
            span=(right-station <= length+.003),
            absolute=terminal_ok and abs(station-absolute) <= .008 and abs(station-self.registered_s) <= .008
                     and abs(right-self.right_s) <= .003)
        fragment = self.candidate.get('stereo_fragment')
        wrong = bool(fragment and fragment.get('rejected'))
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

    def commit(self, tick, delta, axis):
        step = float(np.linalg.norm(delta))
        if step <= 1.e-9 or abs(delta @ axis) > 1.e-8 or tick <= self.last_tick:
            return
        if tick != self.last_tick+1:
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

    def _verified_wrap(self):
        rows = self.hold_samples
        if len(rows) != 4 or not all(t[3] for t in rows):
            return False
        if any(b[0] != a[0]+1 or b[2] > a[2]+1.e-10 for a,b in zip(rows,rows[1:])):
            return False
        loads = [row[1] for row in rows]
        return sum(loads[2:]) >= sum(loads[:2]) and min(loads[2:]) >= .9*min(loads[:2])

    def update(self, measured, digits, palm, slip, valid, *, relative=False, calm=False,
               hold_sample=None):
        self.delta.fill(0.)
        self.cap = None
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
        self.total += 1
        self.elapsed += 1
        self.low_load = bool(force.sum()+palm < 4.)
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

    def plan(self, evidence, eligible, level, fresh, tick):
        """Plan from the last committed displacement. Only feedback debits budgets."""
        self.permit = False
        self.wait_reason = None
        if evidence == 'reliable' and fresh:
            if self.last_visual != tick:
                self.clear_votes = self.clear_votes+1 if tick==self.last_visual+1 else 1
                self.last_visual = tick
            if self.clear_votes >= 2:
                self.dropout = self.windows = self.visual_waits = 0
            return
        self.clear_votes = 0
        if not eligible or level != 3 or evidence == 'retained':
            return
        self.dropout += 1
        if self.visual_waits >= self.visual_limit or self.windows >= 24 or self.lifetime >= 64:
            self.exhausted = True
            self.wait_reason = ('global_timeout' if self.lifetime>=64 else
                                'event_timeout' if self.windows>=24 else 'visual_timeout')
        elif evidence == 'real_loss':
            self.wait_reason = 'negative_evidence'
        elif .002-self.spent < self.min_step_m:
            self.wait_reason = 'displacement_spent'
        elif evidence == 'directional':
            self.permit = True
        else:
            self.wait_reason = 'no_certified_branch'

    def settle(self, tick, delta, evidence, rejection=None, *, preempted=False, escape=False):
        if tick == self.last_feedback_tick:
            return
        self.last_feedback_tick = tick
        self.last_m = float(np.linalg.norm(delta,axis=1).max())
        self.rejection = rejection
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

    def observe(self, tick, contacts, q, slip):
        # Pad forces come from the tactile wire channels, not joint torques
        # or the palm self-collision force. Do not use node IDs or stations.
        total, palm = contacts['left_total_n'], contacts['left_palm_n']
        digits = contacts['left_loaded_digits']
        loads = contacts.get('left_digit_loads_n')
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
        # Only the opposed thumb can replace the second digit. Reject a
        # closed empty pocket, unmatched loads and a brush on the housing.
        self.geometry = bool(digits == 1 and loads is not None and len(loads)==5
                             and np.isfinite(loads).all() and .5*palm <= loads[0] <= 2.*palm
                             and min(palm,loads[0]) >= .35 and max(loads[1:]) < .03
                             and abs(total-palm-sum(loads)) <= .15*total
                             and 1. <= q[0] <= 1.397 and .50 <= q[1] < 1.025)
        self.absolute = bool(np.isfinite([total,palm,slip]).all() and total >= 4.
                             and palm >= .35 and 0. <= slip < .0065 and (digits>=2 or self.geometry))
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
            if self.left.restart:
                self.anchor.movable = False
                self.anchor.transport = 0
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
            if self.retention_state == 'LOSS_CONFIRMED':
                self.peg = 'real_loss'
            elif self.retention_state == 'VISUAL_CONFIRMED':
                self.peg = 'reliable'
            elif self.retention_state == 'RETENTION_CERTIFIED':
                self.peg = 'retained'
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

        if self.active_send and self.level == 1:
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

    def sense(self, tick, loads, slip, *, fault=False):
        if self.last_tick == tick:
            return
        if self.last_tick+1 != tick:
            self.invalidate()
            self.previous = self.last_slip = None
            self.pads.clear()
            self.weak = 0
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
        absolute = min(t,i)>=.08 and t+i>=.80-1.e-12
        self.weak = 0 if absolute else self.weak+1
        self.hard = bool(fault or not np.isfinite([t,i,slip]).all() or slip>=.0065
                         or growing or danger or fast or not absolute)
        self.fresh = False
        if (fault or min(t,i)<.08 or t+i<.65 or self.weak>2 or slip>=.0065
                or not np.isfinite([t,i,slip]).all() or
                (not absolute and (fast or danger or growing))):
            self.invalidate()
            self.tier = 'lost'
        elif not absolute:
            self.tier = 'weak'
            self.invalidate(keep=True)
        else:
            self.tier = 'normal'
            if self.hard:
                self.invalidate()

    def invalidate(self, keep=False):
        self.authorized = self.fresh = False
        self.issued = -100
        self.evidence.clear()
        if not keep:
            self.reference = None

    def verify(self, tick, epoch, audit, grip):
        if self.epoch != epoch:
            self.invalidate()
            self.epoch = epoch
        if (tick != self.last_tick or audit.get('tick')!=tick or self.tier!='normal'
                or audit.get('tracking_paused') or audit.get('reset') or audit.get('retreating')):
            self.invalidate(keep=self.tier=='weak')
            return False
        if self.hard:
            self.invalidate()
            return False
        if not self.evidence or self.evidence[-1][0]!=tick:
            self.evidence = [(n,p) for n,p in self.evidence if tick-n<=10]
            self.evidence.append((tick, np.array(grip, float)))
        baseline = max(float(np.linalg.norm(grip-v)) for _,v in self.evidence)
        audit['support_baseline_m'] = baseline
        direct = audit.get('local_observation_m')
        match = direct is not None and any(
            p.get('baseline_m',0.)>=.0006 and p.get('corrected_m')==direct
            and not p.get('reject') for p in audit.get('pairs',()))
        self.fresh = bool(audit.get('trusted') and audit.get('verified_local')
            and audit.get('local_validated') and not audit.get('slewing')
            and audit.get('optical_age')==0 and baseline>=.0006 and match)
        if self.fresh:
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

    def stopped(self, fk, final_wrist, eligible):
        steady = self.last_fk is not None and np.linalg.norm(fk-self.last_fk)<.0001
        self.quiet = self.quiet+1 if eligible and steady and not np.any(final_wrist) else 0
        self.last_fk = np.array(fk,float)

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

