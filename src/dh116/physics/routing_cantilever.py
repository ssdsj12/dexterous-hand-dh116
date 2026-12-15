"""Small free-end beam tracker driven by FK, online EI and two calibrated images."""

from functools import lru_cache
import math
import numpy as np


_MAX_ANGLES = np.deg2rad([18.,25.])
_COARSE = np.deg2rad(np.array(np.meshgrid((-18,-12,-6,0,6,12,18),(-25,-16,-8,0,8,16,25))).reshape(2,-1).T)
_FINE = np.deg2rad(np.array(np.meshgrid((-3,0,3),(-3,0,3))).reshape(2,-1).T)
_SAMPLE = np.linspace(.17,1.,8)


def cantilever_tangent(upstream, grip, wrist_direction):
    reference = np.asarray(wrist_direction,dtype=float)
    reference = reference/max(np.linalg.norm(reference),1.e-12)
    upstream = np.asarray(upstream,dtype=float).reshape(-1,3)
    if len(upstream) < 2:
        return reference
    offset = grip-upstream
    station = offset @ reference
    valid = (station >= .018) & (station <= .088) & (np.linalg.norm(offset,axis=1) <= .10)
    if valid.sum() < 2:
        return reference
    # Fit an incoming direction through the measured pinch. Scale points
    # to prevent the distant bend or a single near-pad node dominating.
    chord = np.median(offset[valid]/station[valid,None],axis=0)
    chord /= max(np.linalg.norm(chord),1.e-12)
    direction = .82*chord + .18*reference
    return direction/max(np.linalg.norm(direction),1.e-12)


def cantilever_curve(grip, tangent, length, station_fraction, ei_nm2, weight_per_m):
    tangent = np.asarray(tangent)
    fractions = np.asarray(station_fraction)[...,None]
    distance = length*fractions
    curve = np.asarray(grip) + distance*tangent[...,None,:]
    if ei_nm2 is not None and weight_per_m is not None and ei_nm2 > 0. and weight_per_m >= 0.:
        g = tangent[...,2,None]*tangent - [0.,0.,1.]
        coefficient = min(.030, weight_per_m*length**4/(24.*ei_nm2))
        shape = fractions**2*(6.-4.*fractions+fractions**2)
        curve = curve + coefficient*shape*g[...,None,:]
    return curve


def transport_cantilever(points, previous_grip, previous_rotation, grip, rotation):
    return (np.asarray(points)-previous_grip) @ (rotation@previous_rotation.T).T + grip


def stereo_cantilever_projection(calibration):
    return np.stack([k.numpy() @ np.linalg.inv(pose.numpy())[:3] for k,pose in (
        (calibration.K_left,calibration.T_world_left),(calibration.K_right,calibration.T_world_right))])


def _projected_response(points, projection, raster, *, ray_origin=None, hand_bounds=None, bore=None):
    depth = points @ projection[2,:3]+projection[2,3]
    uv = (points @ projection[:2,:3].T+projection[:2,3])/np.maximum(depth[...,None],1.e-8)
    height,width = raster.shape[-2:]
    inside = (depth > 0.) & (uv[...,0] >= 0.) & (uv[...,0] <= width-1.) & (
        uv[...,1] >= 0.) & (uv[...,1] <= height-1.)
    u = np.clip(uv[...,0],0.,width-1.)
    v = np.clip(uv[...,1],0.,height-1.)
    x,y = np.floor(u).astype(int),np.floor(v).astype(int)
    xx,yy = np.minimum(x+1,width-1),np.minimum(y+1,height-1)
    dx,dy = u-x,v-y
    p = ((1.-dy)*((1.-dx)*raster[y,x]+dx*raster[y,xx])
         + dy*((1.-dx)*raster[yy,x]+dx*raster[yy,xx]))
    if raster.dtype == np.uint8:
        p /= 255.
    weight = inside.astype(float)
    if ray_origin is not None:
        rays = points-ray_origin
        if hand_bounds is not None:
            denominator = np.where(np.abs(rays)<1.e-10,np.copysign(1.e-10,rays),rays)
            for lower,upper in hand_bounds:
                t0,t1 = (lower-ray_origin)/denominator,(upper-ray_origin)/denominator
                first = np.minimum(t0,t1).max(axis=-1)
                last = np.maximum(t0,t1).min(axis=-1)
                hidden = (first < .985) & (last > np.maximum(0.,first))
                weight[hidden] *= .15
        if bore is not None:
            center,axis = bore
            denominator = rays @ axis
            distance = (center-ray_origin) @ axis
            t = np.divide(distance,denominator,out=np.full_like(denominator,2.),where=abs(denominator)>1.e-8)
            crossing = ray_origin+t[...,None]*rays-center
            # De-weight the projected eyelet neighborhood. The image, not a
            # CAD aperture model, supplies any remaining tip information.
            rim_region = (t > 0.) & (t < .98) & (np.linalg.norm(crossing,axis=-1)<.019)
            weight[rim_region] *= .25
    return p, weight


def fit_bilateral_cantilever(grip, tangent, length, ei_nm2, weight_per_m, projection, probabilities, *,
                              count, previous_angles=None, ray_origins=None, hand_bounds=None, bore=None, tip_maps=None):
    tangent = np.asarray(tangent,dtype=float)
    tangent = tangent/max(np.linalg.norm(tangent),1.e-12)
    base = np.linspace(0.,1.,count+1)
    if probabilities is None:
        return cantilever_curve(grip,tangent,length,base,ei_nm2,weight_per_m),np.zeros(2),False
    lateral = np.cross([0.,0.,1.],tangent)
    if np.linalg.norm(lateral) < .05:
        lateral = np.cross([1.,0.,0.],tangent)
    lateral /= np.linalg.norm(lateral)
    vertical = np.cross(tangent,lateral)
    basis = np.stack((lateral,vertical))
    history = np.zeros(2) if previous_angles is None else previous_angles

    def direction(angles):
        vectors = tangent + np.tan(angles) @ basis
        return vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)

    def choose(angles):
        projected = cantilever_curve(grip,direction(angles),length,_SAMPLE,ei_nm2,weight_per_m)
        evidence, available, end_support = [], [], []
        for eye in range(2):
            prob,weights = _projected_response(
                projected,projection[eye],probabilities[eye],
                ray_origin=None if ray_origins is None else ray_origins[eye], hand_bounds=hand_bounds,bore=bore)
            support = weights.sum(axis=1)
            evidence.append((weights*(np.minimum(prob,.9)+.15*prob)).sum(axis=1)/np.maximum(support,1.e-9))
            available.append((support >= 2.75) & ((weights*(prob>=.25)).sum(axis=1) >= 2.0))
            if tip_maps is not None:
                endpoint, end_weight = _projected_response(
                    projected[:,-1:],projection[eye],tip_maps[eye],
                    ray_origin=None if ray_origins is None else ray_origins[eye],hand_bounds=hand_bounds,bore=bore)
                end_support.append((endpoint*end_weight)[:,0])
        bilateral = np.minimum(*evidence)
        if end_support:
            bilateral += .50*np.minimum(*end_support)
        deviation = angles/_MAX_ANGLES
        regularizer = .045*np.square(deviation).sum(axis=1)
        continuity = .022*np.minimum(np.square((angles-history)/_MAX_ANGLES),1.).sum(axis=1)
        scores = np.where(available[0] & available[1],bilateral-regularizer-continuity,-np.inf)
        index = int(np.argmax(scores))
        return angles[index],scores[index]

    angles,score = choose(_COARSE)
    if np.isfinite(score):
        for offsets in (_FINE, _FINE/3.):
            candidate,improvement = choose(np.clip(angles+offsets,-_MAX_ANGLES,_MAX_ANGLES))
            if improvement > score:
                angles,score = candidate,improvement
    accepted = bool(score >= .19)
    angles = angles if accepted else np.zeros(2)
    return cantilever_curve(grip,direction(angles),length,base,ei_nm2,weight_per_m),angles,accepted


_LIVE_COARSE = np.stack(np.meshgrid(
    np.deg2rad([-18,-9,0,9,18]), np.deg2rad([-24,-12,0,12,24]), [.055,.070,.085,.100,.115]),
    axis=-1).reshape(-1,3).astype(np.float32)
_LIVE_OFFSETS = np.stack(np.meshgrid(
    np.deg2rad([-4,0,4]), np.deg2rad([-5,0,5]), [-.007,0.,.007]),
    axis=-1).reshape(-1,3).astype(np.float32)
_LIVE_MIN = np.array([-np.deg2rad(18),-np.deg2rad(25),.055], dtype=np.float32)
_LIVE_MAX = np.array([np.deg2rad(18),np.deg2rad(25),.115], dtype=np.float32)
_BODY_SAMPLES = np.array([.22,.37,.52,.67,.82,1.], dtype=np.float32)
_POST_SAMPLES_M = np.array([.005,.012,.020], dtype=np.float32)


def cantilever_send_tangent(upstream, grip, wrist, bore_axis):
    """Retain measured incoming pitch, with yaw on the registered send heading."""
    upstream_tangent = cantilever_tangent(upstream, grip, wrist)
    heading = .65*np.asarray(bore_axis) + .35*np.asarray(wrist)
    heading = heading[:2]/max(np.linalg.norm(heading[:2]),1.e-8)
    pitch = np.clip(upstream_tangent[2],-.65,.65)
    return np.r_[heading*np.sqrt(1.-pitch*pitch),pitch]


def cantilever_pixel_evidence(probabilities, image, reference, *, projection=None, segments=(), hand_bounds=None):
    """Downweight stationary pixels using same-trial, lighting-normalized RGB."""
    evidence = np.asarray(probabilities,dtype=np.float32)
    if probabilities.dtype == np.uint8:
        evidence *= 1./255.
    if image is None or reference is None:
        return evidence
    height,width = evidence.shape[-2:]
    if image.shape != evidence.shape or reference.shape != evidence.shape:
        raise ValueError('cantilever images must match the calibrated probability raster')
    for eye in range(2):
        current = image[eye].astype(np.float32)
        background = reference[eye].astype(np.float32)
        probe = current[::32,::32] - background[::32,::32]
        illumination = np.clip(np.median(probe),-20.,20.)
        changed = np.clip((np.abs(current-background-illumination)-3.)/15.,0.,1.)
        # Retain limited support for a still or genuinely low-contrast wire.
        reliability = .42 + .58*changed
        if projection is not None and (segments or hand_bounds is not None):
            import cv2

            mat = projection[eye]
            def project(points):
                q = np.asarray(points) @ mat[:,:3].T+mat[:,3]
                if np.any(q[:,2] <= 0.) or not np.isfinite(q).all():
                    return None
                return np.clip(np.rint(q[:,:2]/q[:,2,None]),-32000,32000).astype(np.int32)
            static = np.zeros((height,width),dtype=np.uint8)
            ring_mask = np.zeros((height,width),dtype=np.uint8)
            for endpoints, support_m in segments:
                pts = np.asarray(endpoints, dtype=np.float32)
                pix = project(pts)
                spread = project(pts[0] + [[0.,0.,support_m],[0.,0.,-support_m]])
                if pix is None or spread is None:
                    continue
                footprint = int(np.clip(np.linalg.norm(spread[1]-spread[0]),3,100))
                cv2.line(static,tuple(pix[0]),tuple(pix[1]),1,footprint)
                # First static segment [bore_center, [front_x, cy, cz]] marks the bore eyelet.
                # Suppress stationary annular metal-ring pixels (r in [8mm, 17mm]) while keeping center open.
                if abs(float(pts[0,1] - pts[1,1])) < 1.e-4 and abs(float(pts[0,2] - pts[1,2])) < 1.e-4:
                    angles_ring = np.linspace(0., 2.*np.pi, 24, endpoint=False)
                    outer_3d = pts[0] + np.column_stack((.017*np.cos(angles_ring), np.zeros(24), .017*np.sin(angles_ring)))
                    inner_3d = pts[0] + np.column_stack((.0075*np.cos(angles_ring), np.zeros(24), .0075*np.sin(angles_ring)))
                    outer_px, inner_px = project(outer_3d), project(inner_3d)
                    if outer_px is not None and inner_px is not None:
                        cv2.fillPoly(ring_mask, [outer_px], 1)
                        cv2.fillPoly(ring_mask, [inner_px], 0)
            reliability[static!=0] *= .36+.64*changed[static!=0]
            reliability[ring_mask!=0] *= .18+.82*changed[ring_mask!=0]
            if hand_bounds is not None:
                for low,high in hand_bounds:
                    corners = np.stack(np.meshgrid(*zip(low,high)),axis=-1).reshape(-1,3)
                    region = project(corners)
                    if region is not None:
                        mask = np.zeros((height,width),dtype=np.uint8)
                        cv2.fillConvexPoly(mask,cv2.convexHull(region),1)
                        reliability[mask!=0] *= .72
        evidence[eye] *= reliability
    return evidence


def _sample_bilateral(projection, points, raster):
    """Project and interpolate all two-eye and hypothesis samples in one batch."""
    import cv2

    q = points @ np.swapaxes(projection[:,:,:3],-1,-2)+projection[:,None,:,3]
    height,width = raster.shape[-2:]
    uv = q[...,:2]/np.maximum(q[...,2,None],1.e-6)
    x,y = uv[...,0],uv[...,1]
    valid = (q[...,2]>0.) & (x>=0.) & (x<width-1) & (y>=0.) & (y<height-1)
    y = np.where(valid,y+np.array([[0.],[height]],dtype=np.float32),-1.)
    p = cv2.remap(raster.reshape(2*height,width),x.copy(),y,cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return p*valid


def registered_cantilever_history(previous, span_m):
    """Limit the free-length prior to the registered tabletop grasp uncertainty."""
    if previous is None or span_m is None or not .058 <= span_m <= .132:
        return previous
    angles = np.array(previous, copy=True)
    angles[2] = np.clip(angles[2], span_m-.003, span_m+.003)
    return angles


def fit_live_cantilever(grip, tangent, length, ei_nm2, weight_per_m, projection, evidence, *,
                        count, previous=None, tip_maps=None, dark=False):
    """Fit signed yaw, pitch and free length against bilateral body and termination evidence."""
    base = np.linspace(0.,1.,count+1)
    length = float(np.clip(length,.055,.115))
    default = np.array([0.,0.,length],dtype=np.float32)
    if previous is not None:
        default[2] = previous[2]
    if evidence is None:
        return cantilever_curve(grip,tangent,default[2],base,ei_nm2,weight_per_m),default,False

    tangent = np.asarray(tangent,dtype=np.float32)
    tangent /= max(np.linalg.norm(tangent),1.e-8)
    lateral = np.array([-tangent[1],tangent[0],0.],dtype=np.float32)
    lateral /= max(np.linalg.norm(lateral),1.e-8)
    basis = np.stack((lateral,np.cross(tangent,lateral)))
    projection = np.asarray(projection,dtype=np.float32)
    grip = np.asarray(grip,dtype=np.float32)
    bend = (weight_per_m/(24.*ei_nm2)
            if ei_nm2 is not None and ei_nm2 > 0. and weight_per_m is not None else 0.)
    # Stage D supplies measured mask quality, Stage C still uses its bool API.
    if isinstance(dark, tuple):
        weak = 1.-float(np.clip(dark[0],0.,1.))
        angle_weight, length_weight = .032+.028*weak, .018+.027*weak
        keep_threshold, accept_threshold = .20+.04*weak, .10+.08*weak
    else:
        angle_weight, length_weight = (.060,.045) if dark else (.032,.018)
        keep_threshold, accept_threshold = (.24,.18) if dark else (.20,.10)
    history = default if previous is None else previous
    samples = len(_BODY_SAMPLES)+len(_POST_SAMPLES_M)
    end = len(_BODY_SAMPLES)-1

    def direction(params):
        v = tangent + np.tan(params[...,:2]) @ basis
        return v/np.sqrt(np.sum(v*v,axis=-1,keepdims=True))

    def choose(params):
        dirs = direction(params)
        length_m = params[:,2,None]
        stations = np.concatenate((length_m*_BODY_SAMPLES,length_m+_POST_SAMPLES_M),axis=1)
        ratio = stations/length_m
        shape = ratio**2*(6.-4.*ratio+ratio**2)
        gravity = dirs[:,2,None]*dirs - np.array([0.,0.,1.],dtype=np.float32)
        curve = grip+stations[...,None]*dirs[:,None,:]
        curve += (np.minimum(.03,bend*length_m**4)*shape)[...,None]*gravity[:,None,:]
        p = _sample_bilateral(projection,curve.reshape(-1,3),evidence).reshape(2,len(params),samples)
        # Evaluate the two complete projected segments rather than accepting
        # a strong monocular match from a stem or pegboard edge.
        arbor = p[:,:,:end+1]
        front = arbor.mean(axis=2)
        # Stationary residuals below half of the preceding strand response
        # do not extend a visible termination into the background.
        past = np.maximum(0.,p[:,:,end+1:]-.50*arbor[:,:,:end].mean(axis=2,keepdims=True)).mean(axis=2)
        score = np.min(front-.50*past,axis=0) + .12*np.min(p[:,:,end],axis=0)
        if tip_maps is not None:
            tips = _sample_bilateral(projection,curve[:,end,:],tip_maps)
            if tip_maps.dtype == np.uint8:
                tips = tips.astype(np.float32)*(1./255.)
            score += .21*np.min(tips*p[:,:,end],axis=0)
        score -= angle_weight*np.sum((params[:,:2]/_MAX_ANGLES.astype(np.float32))**2,axis=1)
        score -= length_weight*((params[:,2]-length)/.040)**2
        if previous is not None:
            score -= .055*np.minimum(2.5,np.sum(((params-history)/[.065,.080,.014])**2,axis=1))
        else:
            score -= .016*np.minimum(1.,np.sum(((params-history)/[.30,.40,.025])**2,axis=1))
        support = (arbor>.12).sum(axis=2)
        score = np.where(np.min(support,axis=0)>=3,score,-np.inf)
        best = int(np.argmax(score))
        return params[best],float(score[best])

    fine_offsets = (.45*_LIVE_OFFSETS).astype(np.float32)
    local = None if previous is None else choose(np.clip(previous+fine_offsets,_LIVE_MIN,_LIVE_MAX))
    if local is not None and local[1] >= .52:
        params, score = local
    else:
        params, score = choose(_LIVE_COARSE)
        if np.isfinite(score):
            refined, better = choose(np.clip(params+_LIVE_OFFSETS,_LIVE_MIN,_LIVE_MAX))
            if better > score:
                params, score = refined, better
        if local is not None and local[1] >= keep_threshold and (
                not np.isfinite(score) or score <= local[1] + .18):
            params, score = local
    if previous is not None and np.isfinite(score) and float(np.linalg.norm(params[:2]-previous[:2])) <= .16:
        params = (.50*params + .50*previous).astype(np.float32)
    accepted = score >= accept_threshold
    if not accepted:
        params = default
    return cantilever_curve(grip,direction(params),float(params[2]),base,ei_nm2,weight_per_m),params,accepted


def stereo_supported_cantilever(wire, grip, axis, span, beam):
    """Fit the free end from a stereo fragment that reaches back to the measured pinch."""
    if wire is None or not wire.valid or wire.confidence < .55:
        return None
    confidence = wire.confidence if wire.tip_confidence is None else wire.tip_confidence
    tip = (wire.tip_m if wire.tip_valid and confidence >= .70 and wire.tip_source != 'predicted'
           else None)
    best = None
    for fragment in np.split(wire.points_m, np.flatnonzero(np.diff(wire.segment_ids)) + 1):
        if len(fragment) < 5 or not np.isfinite(fragment).all():
            continue
        # Stereo fragment order is unrelated to the material direction.
        along = (fragment - grip) @ axis
        if along[0] > along[-1]:
            fragment = fragment[::-1]
        distances = np.linalg.norm(fragment - grip, axis=1)
        root = int(np.argmin(distances))
        points = fragment[root:]
        if len(points) < 5 or distances[root] > .015:
            continue
        edges = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(edges > .016) or np.any(edges < 1.e-6):
            continue
        station = distances[root] + np.r_[0., np.cumsum(edges)]
        advanced = (points - grip) @ axis
        if (not .68 * span <= station[-1] <= span + .010
                or advanced[-1] < .55 * span or np.any(np.diff(advanced) < -.004)):
            continue

        # A global stereo tip may belong to the other dangling strand. Only
        # use it if it terminates this very fragment.
        supported_tip = (tip is not None and np.isfinite(tip).all()
                         and np.linalg.norm(tip - points[-1]) <= .006)
        measured_to_end = supported_tip or abs(station[-1] - span) <= .004
        rank = (measured_to_end, min(station[-1], span) - distances[root])
        if best is None or rank > best[0]:
            best = rank, station, points, tip if supported_tip else None
    if best is None:
        return None

    (measured_to_end, _), station, points, endpoint = best
    arc = np.linspace(0., span, len(beam))
    if measured_to_end:
        station = station * span / station[-1]
        if endpoint is not None:
            points = points.copy()
            points[-1] = endpoint
    nodes = np.column_stack([
        np.interp(arc, np.r_[0., station], np.r_[grip[i], points[:, i]]) for i in range(3)
    ])
    beyond = arc > station[-1]
    if beyond.any():
        # Preserve the constitutive model's remaining curvature, but start
        # that prediction at the distal end of the measured fragment.
        model_at_edge = np.array([np.interp(station[-1], arc, component) for component in beam.T])
        nodes[beyond] += beam[beyond] - model_at_edge
    nodes[0] = grip
    return nodes, 'connected_stereo' if measured_to_end else 'connected_stereo_partial'


def _tabletop_chord_floor(span, beam, station_uncertainty=.003):
    """Arc length bounds reach from above. Allow foreshortening and a hidden grip root."""
    if beam is None:
        return .80*span
    delta = np.diff(beam, axis=0)
    length = float(np.linalg.norm(delta, axis=1).sum())
    chord = beam[-1]-beam[0]
    reach = np.linalg.norm(chord)
    droop = np.linalg.norm(np.cross(beam-beam[0], chord), axis=1).max()/max(reach, 1.e-9)
    # Projected loss under bending, plus uncertainty of the occluded terminal station.
    # Conservative lower envelope of the measured discrete elastica and
    # the constant-curvature arc with the observed sagitta. Station slack
    # only reduces the lower censoring threshold, never the reach ceiling.
    theta = 4.*math.atan2(2.*droop, max(reach,1.e-10))
    arc_loss = span*(1.-math.sin(theta*.5)/(.5*theta)) if theta>1.e-7 else 0.
    loss = max(0.,length-reach,arc_loss,8.*droop**2/(3.*span))
    uncertainty = float(np.clip(station_uncertainty,0.,.008))
    return max(.70*span, span-min(.20*span, .018)-loss-uncertainty)


_DISTAL_ABSCISSA = np.linspace(0., 1., 25)
_DISTAL_NORMALS = np.arange(-8., 9.)
_DISTAL_GRID = _DISTAL_NORMALS[None, :, None]
_DISTAL_STATIONS = _DISTAL_ABSCISSA[:, None]
_DISTAL_NEAR = np.arange(3, 7)[:, None]
_DISTAL_TAIL = np.arange(9, 17)[:, None]
_DISTAL_RAMPS = {n:np.linspace(0., 1., n) for n in range(7, 26)}
_DISTAL_INDICES = np.arange(25)
_DISTAL_DILATE = np.ones((3,3),np.uint8)
_DISTAL_ERODE = np.ones((37,37),np.uint8)


def _disparity_filter(n):
    # One small, fixed smooth fit over the connected visible suffix. The
    # actual stereo samples still bound the reprojection of every station.
    t = np.linspace(-1.,1.,n)
    design = np.stack([np.ones(n),t,t*t],axis=1)
    return design @ np.linalg.pinv(design)


_DISTAL_FILTERS = {n:_disparity_filter(n) for n in range(7,26)}


@lru_cache(maxsize=8)
def _distal_calibration(key):
    """Cache only immutable calibration data. Mutable poses and masks stay per-frame."""
    cams = np.frombuffer(key, dtype=np.float64).reshape(2, 3, 4)
    left, right = cams
    inverses = np.linalg.inv(cams[:, :, :3])
    centers = [-inv @ p[:, 3] for inv, p in zip(inverses, cams)]
    rectified = (np.array_equal(left[:, :3], right[:, :3])
                 and np.array_equal(left[1:, 3], right[1:, 3])
                 and abs(left[0, 3]-right[0, 3]) > 1.e-9)
    # P=[M|p] has null vector [C,1] and right inverse [inv(M);0].
    x, y, z = right[:, :3] @ centers[0] + right[:, 3]
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    fundamental = cross @ right[:, :3] @ inverses[0]
    return cams, inverses, centers, fundamental, rectified


def _ordered_distal_segment(views, components, grip, finger, end, span, counts=None,
                             fundamental=None, unproject=None, endpoints=None, *,
                             roots=None, projected=None, second=False):
    """Follow one connected component in each crop from the visible finger exit.

    Search normal to the projected chord. Only a prefix hidden by the fingers
    may be absent. The FK endpoint merely orders the rays, it is not a vote.
    """
    def fail(reason):
        if counts is not None:
            counts[reason] = counts.get(reason,0)+1
        return None
    abscissa, normals = _DISTAL_ABSCISSA, _DISTAL_NORMALS
    import cv2
    chain = []
    for eye, (_, _, origin, cam) in enumerate(views):
        root = roots[eye] if roots is not None else cam[:, :3] @ grip + cam[:, 3]
        q = projected[eye] if projected is not None else cam[:, :3] @ end + cam[:, 3]
        if min(root[2], q[2]) <= 0.:
            return fail('negative_depth')
        start, stop = root[:2]/root[2]-origin, q[:2]/q[2]-origin
        # Epipolar correction moves the projected endpoint by up to 1.2 px.
        # Trace from the actual per-eye support pixel, then test reprojection
        # against the triangulated curve. Never start on a rounded background row.
        if endpoints is not None:
            stop = endpoints[eye]-origin
        v = stop-start
        length = math.hypot(v[0], v[1])
        if length < 7.:
            return fail('short_projection')
        n = np.array([-v[1], v[0]])/length
        rays = start+_DISTAL_STATIONS*v
        xy = np.rint(rays[:, None]+_DISTAL_GRID*n).astype(int)
        x, y = xy[:, :, 0], xy[:, :, 1]
        labels = components[eye]
        h, w = labels.shape
        inside = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        complete = inside.all()
        if second:
            # Every viable suffix contains all seven terminal stations.
            # Reject a geometric gap before repeating the branch walk.
            if complete and not labels[y[-7:], x[-7:]].any(axis=1).all():
                return fail('mask_break')
        if labels.dtype == np.uint8:
            # Label the original, undilated support only after depth, reach
            # and projection screens. Reuse the result for the second pair.
            _, labels = cv2.connectedComponents(labels, connectivity=8, ltype=cv2.CV_16U)
            components[eye] = labels
        if complete:
            ids = labels[y, x]
        else:
            ids = np.zeros_like(x)
            ids[inside] = labels[y[inside], x[inside]]
        # Only the centre and its two neighbours satisfy the 1.5 px veto.
        centre = len(normals)//2
        closest = centre if ids[-1,centre] else centre-1 if ids[-1,centre-1] else centre+1
        label = ids[-1, closest]
        if not label:
            return fail('missing_end_label')
        same = ids == label
        # Work backwards from the observed endpoint. A connected component can
        # loop back across one normal more than once. Never average two limbs.
        widths = same.sum(axis=1)
        first = int((widths > 0).argmax())
        if first > 18 or not widths[first:].all():
            return fail('mask_break')
        lo = same.argmax(axis=1)
        hi = len(normals)-1-same[:, ::-1].argmax(axis=1)
        split = (hi-lo+1 > widths)
        if split[first:].any():
            last = closest
            for i in range(len(same)-1, first-1, -1):
                if split[i]:
                    row = same[i]
                    run = row.nonzero()[0]
                    nearest = int(run[abs(run-last).argmin()])
                    left = right = nearest
                    while left and row[left-1]:
                        left -= 1
                    while right+1 < len(row) and row[right+1]:
                        right += 1
                    lo[i], hi[i] = left, right
                else:
                    nearest = min(max(last, lo[i]), hi[i])
                if abs(nearest-last) > 3:
                    return fail('branch_discontinuity')
                last = nearest
        offset = .5*(lo+hi)+normals[0]
        if abs(np.diff(offset[first:])).max() > 3.:
            return fail('ridge_jump')
        chain.append((first, rays+offset[:, None]*n+origin))
    first = max(row[0] for row in chain)
    cams = [row[3] for row in views]
    # Use nearby ordered stations on the same connected component. Correct
    # perspective foreshortening along the segment, never across a mask gap.
    u, v = (row[1][first:] for row in chain)
    if fundamental is not None:
        indices = _DISTAL_INDICES[:len(u)]
        if unproject is not None:
            # Parallel pinholes have horizontal epipolar lines.
            signed = v[1:-1,1]-u[1:-1,1]
            grad = .5*(v[2:,1]-v[:-2,1])
        else:
            lines = u[1:-1] @ fundamental[:,:2].T+fundamental[:,2]
            normal = lines[:,:2]
            norm = np.maximum(1.e-10,np.hypot(normal[:,0],normal[:,1]))
            signed = (np.einsum('ij,ij->i',normal,v[1:-1])+lines[:,2])/norm
            grad = .5*np.einsum('ij,ij->i',normal,v[2:]-v[:-2])/norm
        shift = np.zeros(len(u))
        shift[1:-1] = -signed*grad/(grad*grad+.25)
        matched = indices + np.clip(shift,-1.5,1.5)
        matched = np.maximum.accumulate(matched-.25*indices)+.25*indices
        matched = np.minimum(matched,indices+.75*(indices[-1]-indices))
        j = np.minimum(matched.astype(int),len(v)-2)
        v = v[j]+(matched-j)[:,None]*(v[j+1]-v[j])
    if unproject is None:
        path = cv2.triangulatePoints(*cams,u.T,v.T).T
        if np.min(abs(path[:, 3])) < 1.e-9:
            return fail('ill_conditioned')
        path = path[:, :3]/path[:, 3:]
    else:
        # Regularize disparity, not 3D positions. Never interpolate between
        # different components, create supporting pixels, or change the tip.
        disparity = u[:,0]-v[:,0]
        smooth = _DISTAL_FILTERS[len(u)] @ disparity
        # Fix the verified terminal disparity. The hot tip label is not
        # necessarily the midpoint of the last normal on a thick mask.
        if endpoints is not None:
            q = projected[0] if projected is not None else cams[0][:,:3] @ end + cams[0][:,3]
            target = (cams[0][0,3]-cams[1][0,3])/q[2]
            smooth += _DISTAL_RAMPS[len(u)]*(target-smooth[-1])
        adjust = .5*(smooth-disparity)
        lu,rv = u.copy(),v.copy()
        lu[:,0] += adjust
        rv[:,0] -= adjust
        path = unproject(lu,rv)
        if not np.isfinite(path).all():
            return fail('ill_conditioned')
    rel = path-grip
    if np.min(rel @ finger) < -.002:
        return fail('proximal_reversal')
    if np.max(np.linalg.norm(rel, axis=1)) > span+.006:
        return fail('over_length')
    if np.max(np.linalg.norm(np.diff(path,axis=0),axis=1)) > .012:
        return fail('adjacent_depth_jump')
    if unproject is not None:
        # Both eyes have identical residual norms after symmetric correction.
        worst = float(np.hypot(adjust, .5*(u[:,1]-v[:,1])).max())
    else:
        worst = 0.
        for cam, curve in zip(cams, (u,v)):
            p = path @ cam[:, :3].T+cam[:, 3]
            worst = max(worst, float(np.linalg.norm(p[:, :2]/p[:, 2:]-curve, axis=1).max()))
    if worst > 1.5:
        return fail('stereo_residual')
    return float(1.-abscissa[first]), worst, path


def _arc_envelope(chord, cosine, span):
    """Bound chord/tangent deflection using the circular elastica limit.
    The first terms of sinc(acos(u)) in (1-u) determine the chord at
    fixed launch angle. Allow nonuniform bending but not a folded branch.
    """
    x = np.maximum(0.,1.-cosine)
    reach = span*(1.-x/3.-x*x/45.)
    return ((cosine >= .70) & (chord >= .70*span)
            & (chord <= np.minimum(span+.006,reach+.006)))


# Fixed derivative stencil for a resolved tube end (diameter 5--7 px).
# Only rectified, approximately horizontal projections use this estimator.
_CAP_FILTER = np.zeros((7,7),np.float32)
_CAP_FILTER[[1,2,3,4,5],[5,6,6,6,5]] = [.55,1.,1.,1.,.55]
_CAP_FILTER[[1,2,3,4,5],[3,4,4,4,3]] = [-.25,-.4,-.4,-.4,-.25]
_CAP_DISC = np.ones((7,7),np.uint8)
_CAP_DY = np.arange(-2,3)[:,None]
_CAP_DX = np.arange(6)[None,:]
_CAP_STEPS = np.arange(12)[:,None]


def _cap_branch(mask,root,end):
    """Require one unbroken distal suffix on the undilated probability mask."""
    leg = end-root
    if np.linalg.norm(leg)<14.:
        return False
    path = np.rint(end-_CAP_STEPS*leg/np.linalg.norm(leg)).astype(int)
    x,y = path.T
    return bool(np.min(path)>=0 and x.max()<mask.shape[1] and y.max()<mask.shape[0]
                and np.min(mask[y,x])>=40)


def _cap_profile(crop, root, direction, radius_px):
    import cv2
    rgb,p,t,_,origin = crop
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb*(255. if rgb.max()<=1. else 1.),0.,255.).astype(np.uint8)
    if p.dtype.kind=='f' and p.max()<=1.:
        p = p*255.
    if t.dtype.kind=='f' and t.max()<=1.:
        t = t*255.
    # No colour model. Orientation-independent polarity on the mask-supported
    # silhouette, with a separate tip-head response in both cameras.
    gray = cv2.addWeighted(cv2.addWeighted(rgb[0],.5,rgb[1],.5,0.),2/3,rgb[2],1/3,0.,dtype=cv2.CV_32F)
    dx = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=.25)
    edge = cv2.filter2D(dx,-1,_CAP_FILTER)
    response = abs(edge)
    tips = cv2.dilate(t,_CAP_DISC)
    valid = ((response==cv2.dilate(response,_CAP_DISC)) & (response>=24)
             & (p>=150) & (tips>=92))
    loc = cv2.findNonZero(valid.view(np.uint8))
    if loc is None:
        return None
    xy = loc.reshape(-1,2)
    xy = xy[(xy.min(axis=1)>=6) & (xy[:,0]<p.shape[1]-6) & (xy[:,1]<p.shape[0]-6)
            & ((xy+origin-root)@direction>14.*np.linalg.norm(direction))]
    if not len(xy):
        return None
    x,y = xy.T
    val = response[y,x]
    a,b = response[y+1,x],response[y-1,x]
    cy = y+1.+.5*(a-b)/(2.*val-a-b+.001)
    sign = np.sign(edge[y,x])
    grad = np.maximum(0.,dx[y[:,None,None]+_CAP_DY,x[:,None,None]+_CAP_DX]*sign[:,None,None])
    rows = grad.sum(axis=2)
    abscissae = (grad*_CAP_DX).sum(axis=2)/(rows+.001)
    # The centroid of the half-disc normal fan sits inside its outer rim.
    cx = x+.5+abscissae[:,1:4].mean(axis=1)-radius_px/np.sqrt(3.)
    xx,yy = cx.astype(int),cy.astype(int)
    samples = gray[yy[:,None,None]+_CAP_DY[1:4],xx[:,None,None]+np.arange(-4,6)].mean(axis=1)
    outer = samples[:,-2:].mean(axis=1)
    ok = ((rows[:,1:4].min(axis=1) >= .36*val)
          & (sign*(outer-samples[:,:3].mean(axis=1))>=8.)
          & (sign*(outer-samples[:,3:5].mean(axis=1))>=8.))
    if not ok.any():
        return None
    return np.column_stack((cx+origin[0],cy+origin[1],sign,tips[y,x],val))[ok],p


def _stereo_end_cap(crops, cams, inverse, camera, grip, finger, forward, span, radius,
                    hypotheses, counts):
    """Triangulate a masked end-cap, excluding interior peaks and finger silhouettes."""
    roots = cams[:,:,:3]@grip+cams[:,:,3]
    target = roots+(cams[:,:,:3]@finger)*span
    if min(roots[:,2].min(),target[:,2].min()) <= 0.:
        return None
    uv = roots[:,:2]/roots[:,2:]
    direction = target[:,:2]/target[:,2:]-uv
    profiles = []
    focal = np.linalg.norm(cams[0,0,:3]-cams[0,2,:3]*(cams[0,0,:3]@cams[0,2,:3]))
    for k,crop in enumerate(crops):
        width = radius*focal/target[k,2]
        if not 2.3<=width<=3.6 or direction[k,0]<abs(direction[k,1]):
            counts['cap_projection'] = 1
            return None
        prof = _cap_profile(crop,uv[k],direction[k],width)
        if prof is None:
            counts['cap_profile'] = 1
            return None
        profiles.append(prof)
    a,b = (profile[0] for profile in profiles)
    ii,jj = np.nonzero((abs(a[:,None,1]-b[None,:,1])<=1.5) & (a[:,None,2]==b[None,:,2])
                       & (a[:,None,0]-b[None,:,0]>1.))
    if not len(ii):
        counts['cap_epipolar'] = 1
        return None
    left,right = a[ii],b[jj]
    depth = (cams[0,0,3]-cams[1,0,3])/(left[:,0]-right[:,0])
    ray = np.column_stack((left[:,0],.5*(left[:,1]+right[:,1]),np.ones(len(ii))))@inverse.T
    # The visible surface lies in front of the centreline. Bound the
    # depth correction by the projected radius, never by an FK tip target.
    z = depth+.8*radius
    xyz = camera+ray*z[:,None]
    delta = xyz-grip
    chord = np.linalg.norm(delta,axis=1)
    projected = delta@finger
    ok = (_arc_envelope(chord,projected/np.maximum(chord,1.e-10),span)
          & (delta@forward>0.) & (projected>=.48*span)
          & (delta[:,2]-chord*finger[2]<=2.*radius))
    epi = abs(left[:,1]-right[:,1])
    worst = np.hypot(.5*epi,(left[:,0]-right[:,0])*(1.-depth/z))
    valid = np.flatnonzero(ok & (worst<=1.5))
    counts['cap_geometry'] = int(len(ii)-len(valid))
    out = []
    for j in valid[:8]:
        a,b = left[j],right[j]
        if not all(_cap_branch(profiles[k][1],uv[k]-crops[k][4],point[:2]-crops[k][4])
                   for k,point in enumerate((a,b))):
            counts['mask_break'] = counts.get('mask_break',0)+1
            continue
        strength = min(a[3],b[3])
        strong = bool(epi[j]<=.8 and worst[j]<=.8)
        medium = bool(not strong and strength>=120 and chord[j]<=span)
        if not (strong or medium):
            continue
        out.append(dict(xyz_m=xyz[j].tolist(), tangent=(delta[j]/chord[j]).tolist(),
                        epi_px=float(epi[j]),reproj_px=float(worst[j]),continuity=1.,
                        cost=float(worst[j]+.2*epi[j]-strength/512.), strong=strong,
                        medium=medium,tip_px=[a[:2].tolist(),b[:2].tolist()],
                        tip_peaks=[float(a[3]),float(b[3])],cap=True))
    if not out:
        return None
    out.sort(key=lambda p:p['cost'])
    if hypotheses is not None:
        hypotheses.extend(out[:4])
    return np.asarray(out[0]['xyz_m'])


def tabletop_local_landmark(frame, grip, forward, span, *, floor=None, counts=None,
                            hypotheses=None, rejected=None, general=False, prefilter=True, parity=None):
    """Bilateral free-tip match within two current-frame crops. No crossing semantics."""
    floor = _tabletop_chord_floor(span, None) if floor is None else floor
    if counts is None:
        counts = {}
    def reject(reason):
        counts[reason] = counts.get(reason, 0)+1
    crops = frame.get('distal_crops')
    if not crops or len(crops) != 2:
        reject('crop_missing')
        return None
    import cv2

    def record(reason, point, epipolar, reprojection=None):
        if rejected is not None and len(rejected) < 8:
            rejected.append(dict(reason=reason, xyz_m=point.tolist(), epi_px=float(epipolar),
                                 reproj_px=None if reprojection is None else float(reprojection)))

    finger = frame.get('finger_tangent', forward)
    views = []
    strengths = []
    likelihoods = []
    components = []
    interior = []
    cams, inverses, centers, fundamental, rectified = _distal_calibration(
        np.asarray(frame['projection'], dtype=np.float64).tobytes())
    if rectified and frame.get('tr_active') and frame.get('wire_radius_m'):
        return _stereo_end_cap(crops,cams,inverses[0],centers[0],grip,finger,forward,
                               span,frame['wire_radius_m'],hypotheses,counts)
    for eye, ((rgb, prob, tip, bg, origin), matrix) in enumerate(zip(crops, cams)):
        if prob.dtype.kind == 'f' and prob.max() <= 1.:
            prob = prob*255.
        if tip.dtype.kind == 'f' and tip.max() <= 1.:
            tip = tip*255.
        support = (prob >= 40).astype(np.uint8)
        components.append(support)
        mask = cv2.dilate(support, _DISTAL_DILATE)
        peak = cv2.copyTo(tip,mask).astype(np.float32)
        # Rank only the two independent probability heads. Colour and
        # background never create, veto or rerank a component.
        if hypotheses is not None:
            density = cv2.boxFilter(support,cv2.CV_32F,(7,7),normalize=False)
            allowed = (support>0)&(density>=4)&(density<=35)&(tip>=6)
            score = cv2.addWeighted(tip,.42,prob,.18,0.,dtype=cv2.CV_32F)
            np.maximum(peak,score,out=peak,where=allowed)
        cutoff = 28
        maxima = (peak >= cutoff) & (peak == cv2.dilate(peak,_DISTAL_DILATE))
        peaks = cv2.findNonZero(maxima.view(np.uint8))
        ys, xs = peaks.reshape(-1, 2).T[::-1] if peaks is not None else ([], [])
        if not len(xs):
            reason = 'prob' if not support.any() else 'tip_map'
            reject(('left_' if eye == 0 else 'right_')+reason)
            continue
        # A high peak on a finger or upstream strand must not occupy a
        # top-eight slot when its ray misses the reachable distal half-ball.
        pixels = np.column_stack([xs, ys])+origin
        inv, camera = inverses[eye], centers[eye]
        rays = np.column_stack([pixels, np.ones(len(pixels))]) @ inv.T
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.e-12)
        depth = rays @ (grip-camera)
        offset = camera-grip+depth[:, None]*rays
        # A small pixel margin here only protects rounding. The final
        # triangulated 3D chord must still satisfy the exact bounds.
        room = (span+.009)**2-np.sum(offset**2, axis=1)
        reach = offset @ finger+np.sqrt(np.maximum(0., room))*np.abs(rays @ finger)
        visible = (depth > 0.) & (room >= 0.) & (reach >= .48*span-.003)
        counts['left_ray' if eye == 0 else 'right_ray'] = int((~visible).sum())
        if not visible.any():
            continue
        indices = np.flatnonzero(visible)
        # Same greedy suppression, precompute neighborhood membership once.
        rank = indices[np.argsort(-peak[ys[indices], xs[indices]])[:48]]
        xy = pixels[rank]
        dx = xy[:, None, 0]-xy[None, :, 0]
        dy = xy[:, None, 1]-xy[None, :, 1]
        neighbors = dx*dx+dy*dy < 6.
        excluded = np.zeros(len(rank), dtype=bool)
        order = []
        for j,index in enumerate(rank):
            if not excluded[j]:
                order.append(index)
                if len(order) == 12:
                    break
                excluded |= neighbors[j]
        # Pre-filter the exact "continues past tip" veto before solving depth.
        # A diffuse tip has a broad probability halo. Reject certain interior
        # points by the high-confidence core, then check directional falloff.
        core = (prob >= 155).astype(np.uint8)
        inside = cv2.erode(core,_DISTAL_ERODE)
        x,y = xs[order],ys[order]
        interior.append((inside[y,x]>0)&(x>=18)&(y>=18)&(x<mask.shape[1]-18)&(y<mask.shape[0]-18))
        likelihoods.append((prob,tip))
        strengths.append((peak[ys[order], xs[order]], support))
        points = pixels[order]
        views.append((points, mask, origin, matrix))
    if len(views) != 2:
        return None
    left, right = cams
    left_inv, left_center = inverses[0], centers[0]
    if rectified:
        # Pixel-space least squares for parallel calibrated pinholes.
        # Preserve each abscissa and split the epipolar residual equally.
        def unproject(a,b):
            delta = a[:,0]-b[:,0]
            depth = np.divide(left[0,3]-right[0,3],delta,out=np.full(len(a),np.nan),
                              where=abs(delta)>1.e-10)
            rays = np.empty((len(a),3))
            rays[:,0]=a[:,0]
            rays[:,1]=.5*(a[:,1]+b[:,1])
            rays[:,2]=1.
            return left_center+(rays@left_inv.T)*depth[:,None]
    else:
        unproject = None
    if rectified and (general or parity is not None):
        fast = unproject
        def unproject(a,b):
            # DLT must use the same pixel-space epipolar projection as the
            # analytic solver, not the algebraic midpoint of two skew rays.
            u,v = a.astype(float), b.astype(float)
            u[:,1] = v[:,1] = .5*(u[:,1]+v[:,1])
            h = cv2.triangulatePoints(left,right,u.T,v.T).T
            xyz = h[:,:3]/np.where(abs(h[:,3:])<1.e-12,np.nan,h[:,3:])
            if parity is not None:
                parity.append((fast(a,b), xyz))
            return xyz if general else fast(a,b)
    pairs = []
    uv0, uv1 = views[0][0], views[1][0]
    if rectified:
        residuals = abs(uv0[:,1,None]-uv1[None,:,1])
    else:
        lines = uv0 @ fundamental[:, :2].T+fundamental[:, 2]
        residuals = np.abs(lines[:, :2] @ uv1.T+lines[:, 2:])
        residuals /= np.maximum(1.e-12, np.linalg.norm(lines[:, :2], axis=1)[:, None])
    ia0, ib0 = np.where(residuals <= 2.4)
    counts['epipolar'] = int(residuals.size-len(ia0))
    reject_interior = interior[0][ia0] | interior[1][ib0]
    if parity is not None and rectified and reject_interior.any():
        # Offline oracle. Check every rejected ray pair with DLT as well.
        # At <1.2px residual the 3,4,5px continuation samples are inside
        # the eroded region regardless of projected tangent direction.
        skipped = unproject(uv0[ia0[reject_interior]],uv1[ib0[reject_interior]])
        finite = np.isfinite(skipped).all(axis=1)
        counts['audited_interiors'] = int(reject_interior.sum())
        for camera,uv,ids in ((left,uv0,ia0),(right,uv1,ib0)):
            xyz = skipped[finite] @ camera[:,:3].T+camera[:,3]
            d = xyz[:,:2]/xyz[:,2:]-uv[ids[reject_interior][finite]]
            if np.any(np.linalg.norm(d,axis=1)>1.200001):
                raise AssertionError('interior epipolar correction exceeds certificate')
    if prefilter and reject_interior.any():
        counts['interior_pair'] = int(reject_interior.sum())
        ia0,ib0=ia0[~reject_interior],ib0[~reject_interior]
    if not len(ia0):
        return None
    roots = cams[:, :, :3] @ grip + cams[:, :, 3]
    if rectified:
        # Heat-map peaks are quantized. Project the ray pair onto the
        # local tangent disparity with a strict subpixel trust region;
        # keep the unmodified optical peak for the reprojection veto.
        aa,bb = uv0[ia0].astype(float),uv1[ib0].astype(float)
        root = roots[0]
        direction = left[:, :3] @ finger
        denom = aa*direction[2]-direction[:2]
        offset = root[:2]-aa*root[2]
        along = np.sum(offset*denom,axis=1)/np.maximum(1.e-9,np.sum(denom*denom,axis=1))
        nominal = (left[0,3]-right[0,3])/np.maximum(.01,root[2]+direction[2]*along)
        adjust = np.clip(.42*(nominal-aa[:,0]+bb[:,0]),-.85,.85)
        aa[:,0] += adjust
        bb[:,0] -= adjust
        xyz = unproject(aa,bb)
    else:
        positions = cv2.triangulatePoints(left, right, uv0[ia0].astype(float).T, uv1[ib0].astype(float).T).T
        xyz = positions[:, :3]/np.where(abs(positions[:, 3:]) < 1.e-12, np.nan, positions[:, 3:])
    delta_all = xyz-grip
    chords = np.linalg.norm(delta_all,axis=1)
    physical = (chords>=floor)&(chords<=span+.006)
    cosines = (delta_all @ finger)/np.maximum(chords,1.e-12)
    if frame.get('tr_active'):
        physical = _arc_envelope(chords,cosines,span)
        forward_valid = (delta_all@forward>0.) & (delta_all@finger>=.48*span)
    else:
        forward_valid = (delta_all@forward>0.) & (delta_all@finger>=.48*span) & (cosines>=.94)
    if rectified:
        forward_valid &= (adjust*adjust+.25*residuals[ia0,ib0]**2 <= 1.44)
    valid = physical & forward_valid
    counts['chord'] = int((~physical).sum())
    counts['half_space'] = int((physical & ~forward_valid).sum())
    if rejected is not None:
        for j in np.flatnonzero(~valid & np.isfinite(chords))[:2]:
            record('chord' if not physical[j] else 'half_space',xyz[j],residuals[ia0[j],ib0[j]])
    selected = np.flatnonzero(valid)
    costs = (.5*residuals[ia0,ib0] + 12.*(1.-cosines)
             -.008*(strengths[0][0][ia0]+strengths[1][0][ib0]))
    order = selected[np.argsort(costs[selected])]
    segment_checks = 0
    for j in order[:12]:
        ia, ib = ia0[j], ib0[j]
        a, b, epi = uv0[ia], uv1[ib], float(residuals[ia, ib])
        position = xyz[j]
        delta, chord = delta_all[j], chords[j]
        error = worst = 0.
        continuity = 1.
        depth = []
        if segment_checks >= (1 if hypotheses else 2):
            reject('segment_limit')
            break
        segment_checks += 1
        projected = cams[:, :, :3] @ position + cams[:, :, 3]
        segment = _ordered_distal_segment(views, components, grip, finger, position, span,
                                           counts, fundamental, unproject, (a,b),
                                           roots=roots, projected=projected, second=segment_checks==2)
        if segment is None:
            reject('disconnected_segment')
            record('disconnected_segment',position,epi)
            continue
        fraction, worst, path = segment
        segment_score = .25*worst
        root = path[-6]
        for pixel, (_, mask, origin, cam), (prob,tip), q in zip((a, b), views, likelihoods, projected):
            v = cam[:, :3] @ root + cam[:, 3]
            uv = np.array((v[:2]/v[2], q[:2]/q[2]))
            distance = float(np.linalg.norm(uv[1]-pixel))
            if distance > 1.2 or np.linalg.norm(uv[1]-uv[0]) < 2.:
                reject('reprojection')
                record('reprojection', position, epi, distance)
                break
            worst = max(worst, distance)
            depth.append(float(q[2]))
            # A high-scoring interior ridge is not a terminal point.
            direction = uv[-1]-uv[0]
            direction /= np.linalg.norm(direction)
            beyond = np.rint(uv[-1]-origin + _DISTAL_NEAR*direction).astype(int)
            xx, yy = beyond.T
            if (xx.min() >= 0 and yy.min() >= 0 and xx.max() < mask.shape[1]
                    and yy.max() < mask.shape[0] and mask[yy, xx].sum() >= 3):
                # Permit a supported terminal heat-map peak within a soft
                # halo only with a measured, sustained falloff in this eye.
                index = (pixel-origin).astype(int)
                tail = np.rint(uv[-1]-origin + _DISTAL_TAIL*direction).astype(int)
                tx,ty = tail.T
                if ((not frame.get('tr_active') and cosines[j]<.97) or tx.min()<0 or ty.min()<0 or tx.max()>=mask.shape[1] or ty.max()>=mask.shape[0]
                        or tip[index[1],index[0]] < 120 or prob[index[1],index[0]] < 175
                        or np.count_nonzero(prob[ty,tx] < 155) < 4
                        or prob[ty[-1],tx[-1]] >= 140):
                    reject('continues_past_tip')
                    break
            error += distance
        else:
            leg = position-root
            length = float(np.linalg.norm(leg))
            tangent = leg/max(length, 1.e-9)
            alignment = float(tangent @ delta/chord)
            if (continuity < .83 or alignment < .50 or tangent @ finger < .20
                    or not .08*span <= length <= .48*span or (root-grip) @ forward <= 0.):
                reject('shaft_depth')
                record('shaft_depth', position, epi, worst)
                continue
            strength = min(float(strengths[0][0][ia]), float(strengths[1][0][ib]))
            cost = (.4*error+.2*epi+2.*(1.-continuity)+.8*(1.-alignment)
                    + 2.*abs(length/chord-.22) + max(0., chord-span)*180.-strength/512.)
            pairs.append(dict(xyz_m=position.tolist(), epi_px=epi, reproj_px=worst,
                              depth=depth, continuity=continuity, tangent=tangent.tolist(),
                              visible_fraction=fraction, ordered_segment_m=path[::2].tolist(),
                              cost=float(cost+.5*(1.-fraction)+segment_score), strong=bool(epi <= 1.4 and worst <= .8
                              and alignment >= .75 and continuity >= .91
                              and abs(length/chord-.22) <= .11)))
            if frame.get('tr_active'):
                # A local maximum of the raw tip head in BOTH eyes. The
                # mask-weighted ranking score alone is not tip evidence.
                peaks = []
                for pixel, (_, _, origin, _), (_, tip) in zip((a, b), views, likelihoods):
                    x, y = (pixel-origin).astype(int)
                    value = float(tip[y, x])
                    if value < 120 or value < tip[max(0,y-1):y+2, max(0,x-1):x+2].max():
                        break
                    peaks.append(value)
                row = pairs[-1]
                row.update(tip_px=[a.tolist(), b.tolist()], tip_peaks=peaks, medium=bool(
                    not row['strong'] and len(peaks)==2 and epi<=2. and worst<=1.5
                    and .70*span<=chord<=math.nextafter(span, math.inf) and continuity>=.91))
    if not pairs:
        return None
    pairs.sort(key=lambda x: x['cost'])
    if hypotheses is not None:
        for row in pairs:
            if all(np.linalg.norm(np.subtract(row['xyz_m'], h['xyz_m'])) > .001 for h in hypotheses):
                hypotheses.append(row)
            if len(hypotheses) >= 4:
                break
    return np.array(pairs[0]['xyz_m'])


def _tabletop_distal_candidates(wire, grip, axis, span, *, floor=None, counts=None):
    """Use only connected, forward-facing stereo points distal to the registered grip."""
    floor = _tabletop_chord_floor(span, None) if floor is None else floor
    if wire is None or not wire.valid or wire.confidence < .55:
        if counts is not None:
            counts['wire_confidence'] = 1
        return
    tip = getattr(wire, 'tip_m', None)
    if (wire.tip_valid and tip is not None and wire.tip_source in ('measured', 'bilateral_supported_tip_landmark')
            and (wire.confidence if wire.tip_confidence is None else wire.tip_confidence) >= .70):
        yield np.asarray(tip), 'stereo_tip'
    pts = np.asarray(wire.points_m)
    for piece in np.split(pts, np.flatnonzero(np.diff(wire.segment_ids))+1):
        if len(piece) < 4 or not np.isfinite(piece).all():
            continue
        dist = (piece-grip) @ axis
        if dist[0] > dist[-1]:
            piece, dist = piece[::-1], dist[::-1]
        if dist[-1] < .65*span:
            continue
        # Never splice across a crossing of the grip plane or extrapolate
        # a hidden endpoint from a short upstream fragment.
        piece = piece[np.flatnonzero(dist <= 0.)[-1]+1:] if min(dist) <= 0. else piece
        if len(piece) < 4:
            continue
        chords = np.linalg.norm(piece-grip, axis=1)
        steps = np.diff(piece, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        if (chords.max() > span+.006 or np.any(steps @ axis < -.001)
                or lengths.max() > .016 or lengths.sum() < .012
                or chords[0]+lengths.sum() > span+.008
                or (piece[-1]-piece[0]) @ axis < .65*lengths.sum()
                or chords[-1] < floor):
            if counts is not None:
                key = 'fragment_chord' if chords[-1] < floor or chords.max() > span+.006 else 'fragment_continuity'
                counts[key] = counts.get(key, 0)+1
            continue
        yield piece[-1], 'stereo_fragment'


def tabletop_override_supported(estimate, grip, span, innovation):
    # The +6 mm stereo search tolerance is not extra material. Do not
    # override a conflicting independent model using an overlength chord.
    return bool(innovation <= .008 or np.linalg.norm(estimate-grip) <= span)


def tabletop_finger_tangent(curve, grip, forward):
    """Single supported-end tangent definition shared by controller and crop replay."""
    t = curve[min(2,len(curve)-1)] - grip
    t = t/max(np.linalg.norm(t),1.e-10)
    return t if t@forward>.15 else forward


class TabletopTipTrack:
    """Short FK-relative estimate. Optical support cannot be inferred from a static repeat."""

    def __init__(self):
        from dh116.rl.routing_belief import TipBelief
        self.belief = TipBelief()
        self.pose = None
        self.history = {}
        self.distal_history = []
        self.medium_history = []
        self.medium_pose = None
        self.fk_history = []
        self.local_reference = False
        self.moving_match = {}
        self.last_optical = -100
        self.beam = None
        self.tip = None
        self.trusted_ref = None
        self.pending_candidate = None
        self.interrupted = False

    def interrupt(self):
        # Only the last output and its pose survive as a slew limiter.
        self.history.clear()
        self.distal_history.clear()
        self.medium_history.clear()
        self.medium_pose = None
        self.fk_history.clear()
        self.local_reference = False
        self.moving_match.clear()
        self.last_optical = -100
        self.trusted_ref = self.pending_candidate = None
        self.interrupted = True
        self.belief.update(0, False, fault='grasp_reset')

    def optical_live(self, tick):
        return self.trusted_ref is not None and 0 <= tick-self.last_optical <= 24

    def _coherent(self, tick, kind, tip, grip, rotation, *, horizon, counts):
        history = self.history.setdefault(kind, [])
        local = rotation.T @ (tip-grip)
        history[:] = [row for row in history if 0 < tick-row[0] <= horizon]
        history.append((tick, local, tip.copy()))
        nearby = [(v, point) for _, v, point in history if np.linalg.norm(local-v) <= .004]
        if len(nearby) < 3:
            counts['fk_sparse'] = counts.get('fk_sparse', 0)+1
            return None
        for v, old in nearby[:-1]:
            fk = grip+rotation @ v-old
            advance = tip-old
            length = np.linalg.norm(fk)
            if (length >= .0006 and advance @ fk >= .35*length**2
                    and np.linalg.norm(advance-fk) <= min(.0025, .80*length)):
                center = np.median([item[0] for item in nearby], axis=0)
                return grip+rotation @ center, True
        # A stationary interval may maintain (never create) an association
        # established by actual grip travel. Do not renew the motion timestamp.
        anchor = self.moving_match.get(kind)
        if anchor is not None and tick-anchor[0] <= 24 and np.linalg.norm(anchor[1]-local) <= .003:
            return grip+rotation @ np.median([item[0] for item in nearby], axis=0), False
        counts['fk_motion'] = counts.get('fk_motion', 0)+1
        return None

    def _verify_medium(self, tick, point, grip, rot, row, horizon):
        """Require two disjoint, time-ordered optical baselines from four frames."""
        local = rot.T @ (point-grip)
        tangent = rot.T @ row['tangent']
        raw = np.asarray(row['xyz_m'])
        sample = (tick, local, tangent, grip.copy(), rot.copy(), raw, row['tip_px'])
        history = self.medium_history
        history[:] = [s for s in history if 0 <= tick-s[0] <= horizon]
        # At most one supporting hypothesis per previous exposure.
        near = {}
        for s in history:
            k, offset, direction = s[:3]
            if k == tick or direction @ tangent < .94:
                continue
            distance = np.linalg.norm(local-offset)
            if distance <= .0018 and (k not in near or distance < near[k][0]):
                near[k] = distance, s
        history.append(sample)
        row.update(support_frames=len(near)+1, motion_baselines=0)
        if len(near)<3:
            return None
        # Reusing the preceding movement during a stop cannot refresh a lease.
        if self.medium_pose is not None:
            g, r = self.medium_pose
            if np.linalg.norm(grip-g+(rot-r) @ local) < .0006:
                return None

        frames = [item[1] for item in near.values()] + [sample]
        ticks, offsets, _, positions, rotations, observations, pixels = map(np.asarray, zip(*frames))

        def baselines(start, end):
            # Raw triangulated motion must follow FK. A varying registration
            # correction cannot manufacture an optical observation.
            fk = positions[end]-positions[start] + np.einsum(
                'nij,nj->ni', rotations[end]-rotations[start], offsets[start])
            travel = np.linalg.norm(fk, axis=1)
            advance = observations[end]-observations[start]
            residual = np.linalg.norm(advance-fk, axis=1)
            # Disparity regularization uses FK. An unchanged pair of image
            # peaks cannot supply a baseline even if its fitted depth drifts.
            moved = (pixels[end]!=pixels[start]).any(axis=(1,2))
            valid = (moved & (travel>=.0006) & (residual<=np.minimum(.0018,.75*travel))
                     & (np.einsum('ij,ij->i', advance, fk)>=.40*travel**2))
            return valid, travel, residual

        # The latest possible start of the current interval leaves the
        # largest disjoint prefix in which to find one earlier baseline.
        starts = np.arange(2, len(frames)-1)
        valid, travel, residual = baselines(starts, -1)
        if not valid.any():
            return None
        last = valid.nonzero()[0][-1]
        i = starts[last]
        row['motion_baselines'] = 1
        # A repeated pair of poses (A,B,A,B) is one baseline. The current
        # endpoint must be distinct from both poses of the first interval.
        distance = np.linalg.norm(grip-positions[:i]+(rot-rotations[:i]) @ local, axis=1)
        prior = np.flatnonzero(distance>=.0006)
        if len(prior)<2:
            return None
        a, b = np.triu_indices(len(prior), 1)
        ok, lengths, errors = baselines(prior[a], prior[b])
        if not ok.any():
            return None
        j = ok.nonzero()[0][0]
        witnesses = [prior[a[j]], prior[b[j]], i, -1]
        row.update(motion_baselines=2, baseline_ticks=ticks[witnesses].tolist(),
                   baseline_m=float(min(lengths[j], travel[last])),
                   fk_residual_m=float(max(errors[j], residual[last])))
        return grip+rot @ np.median(offsets[witnesses], axis=0)

    def _verify_local(self, tick, point, grip, rot, row, horizon):
        if row.get('medium'):
            return self._verify_medium(tick, point, grip, rot, row, horizon)
        # Each frame contributes at most one vote to a given hypothesis.
        local = rot.T @ (point-grip)
        tangent = rot.T @ np.array(row['tangent'])
        self.distal_history.append((tick, local, point.copy(), tangent))
        near = {}
        for k, v, world, direction in self.distal_history:
            if k == tick or tick-k > horizon or direction @ tangent < .94:
                continue
            residual = float(np.linalg.norm(local-v))
            if residual < .003 and (k not in near or residual < near[k][0]):
                near[k] = residual, v, world
        row['support_frames'] = len(near)+1
        if len(near) < 2:
            return None
        # A long blind interval requires fresh witnesses. Do not use a
        # pre-occlusion motion baseline to rearm a solitary visible edge.
        if row.get('cap') and tick-max(near)>6:
            return None
        # Do not include incoherent support in the correction median.
        for _, v, old in sorted(near.values(), key=lambda item: item[0]):
            fk = grip+rot @ v-old
            d = float(np.linalg.norm(fk))
            if d < .0006:
                continue
            residual = float(np.linalg.norm(point-old-fk))
            if residual <= min(.0018, .75*d) and (point-old) @ fk >= .40*d*d:
                row.update(fk_residual_m=residual, baseline_m=d)
                agreeing = [item[1] for item in near.values() if item[0] <= .0018]
                if len(agreeing) < 2:
                    continue
                center = np.median([local]+agreeing, axis=0)
                return grip+rot @ center
        return None

    def step(self, tick, frame, wire, beam, span, audit):
        grip = np.asarray(frame['right_fk'])
        rot = np.asarray(frame['right_rotation'])
        axis = np.asarray(frame['exit_axis'])
        if self.pose is not None:
            last, root, orientation, previous_span = self.pose
            if (not 0 < tick-last <= 7 or abs(span-previous_span) > .003
                    or np.linalg.norm(root-grip) > .006 or np.linalg.norm(rot-orientation) > .09):
                self.interrupt()
        reset = self.interrupted
        self.interrupted = False
        previous = previous_tip = None
        if self.pose is not None:
            change = rot @ orientation.T
            if not reset:
                previous = grip+(self.beam-root) @ change.T
            previous_tip = grip+change @ (self.tip-root)
            if reset:
                # No authorization survives loss of contact. Do not move the
                # continuity origin by an unobserved discontinuous FK transform.
                change_m = previous_tip-self.tip
                previous_tip = self.tip+change_m*min(1., .001/max(np.linalg.norm(change_m), 1.e-9))
        self.pose = tick, grip.copy(), rot.copy(), span
        length = np.linalg.norm(np.diff(beam, axis=0), axis=1).sum()
        bounded = float(np.clip(length, span-.008, span+.008))
        candidate = grip+(beam-beam[0])*(bounded/max(length, 1.e-9))
        # The unfiltered proposal is only a same-frame plausibility veto.
        # A rejected beam never enters the FK prediction or model fit history.
        proposal_tip = candidate[-1].copy()
        audit.update(tick=int(tick), bounded_length_m=bounded, tracking_rejection=None,
                     beam_rejection=None, local_crop=bool(frame.get('distal_crops')))
        if previous is not None:
            def tangent(nodes):
                leg = nodes[-1]-nodes[-max(2, len(nodes)//3)]
                return leg/max(np.linalg.norm(leg), 1.e-10)
            a, b = tangent(previous), tangent(candidate)
            angle = float(np.arccos(np.clip(a @ b, -1., 1.)))
            pitch = abs(float(np.arcsin(np.clip(a[2], -1., 1.))-np.arcsin(np.clip(b[2], -1., 1.))))
            jump = float(np.linalg.norm(candidate[-1]-previous[-1]))
            audit.update(fk_innovation_m=jump, tangent_innovation_rad=angle, pitch_innovation_rad=pitch)
            if jump > .005 or angle > .09 or pitch > .065 or not np.isfinite(candidate).all():
                audit['beam_rejection'] = 'position' if jump > .005 else 'tangent_or_pitch'
                candidate = previous
        self.beam = candidate.copy()
        counts = {}
        floor = _tabletop_chord_floor(span, candidate, frame.get('station_uncertainty_m',.003))
        audit.update(rejections=counts, chord_floor_m=float(floor), reset=bool(reset))
        # Local tangent belongs to the supported finger exit, not the fixture.
        frame = dict(frame, finger_tangent=tabletop_finger_tangent(candidate,grip,axis))
        audit['finger_tangent'] = frame['finger_tangent'].tolist()
        choices = list(_tabletop_distal_candidates(wire, grip, axis, span, floor=floor, counts=counts))
        from time import perf_counter
        began = perf_counter()
        pairs, rejected = [], []
        local = tabletop_local_landmark(frame, grip, axis, span, floor=floor, counts=counts,
                                        hypotheses=pairs, rejected=rejected)
        audit.update(stereo_segment_ms=1000.*(perf_counter()-began),
                     local_match=local is not None, pairs=pairs, rejected_pairs=rejected,
                     proposal_tip_m=proposal_tip.tolist())
        if local is not None and not pairs:
            pairs.append(dict(xyz_m=local.tolist(), strong=False, cost=0.))
        choices = [(p, kind, None) for p, kind in choices]
        for row in pairs:
            corrected = frame.get('distal_correct', np.asarray)(np.array(row['xyz_m']))
            row['corrected_m'] = corrected.tolist()
            choices.append((corrected, 'local_stereo', row))
        horizon = 48 if frame.get('tabletop_staged') else 40
        self.distal_history[:] = [r for r in self.distal_history if 0 < tick-r[0] <= horizon]
        self.fk_history[:] = [r for r in self.fk_history if 0 < tick-r[0] <= 10]
        audit['fk_baseline_m'] = max((float(np.linalg.norm(grip-g)) for _, g in self.fk_history),
                                     default=0.)
        self.fk_history.append((tick, grip.copy()))
        reference = candidate[-1] if previous_tip is None else previous_tip
        if self.trusted_ref is not None and not self.optical_live(tick):
            self.trusted_ref = None
            self.moving_match.clear()
        optical = None if self.trusted_ref is None else grip+rot @ self.trusted_ref
        matches, reasons = [], {}
        self.pending_candidate = None
        validated = []
        tr_active = frame.get('tr_active', False)
        if tr_active:
            audit.update(local_evidence_tier=None, appearance_weight=0.)
        if frame.get('tracking_paused') or frame.get('retreating'):
            self.medium_history.clear()
        for point, kind, row in choices:
            chord = np.linalg.norm(point-grip)
            candidate_floor = .70*span if tr_active and row is not None else floor
            if not candidate_floor <= chord <= span+.006 or (point-grip) @ axis <= 0. or (point-grip) @ frame['finger_tangent'] < .48*span:
                if row is not None:
                    row['reject'] = 'outside_distal_span'
                reasons[kind] = 'outside_distal_span'
                counts['chord_or_half_space'] = counts.get('chord_or_half_space', 0)+1
                continue
            if 'bore_center' in frame and 'bore_radial_clearance_m' in frame:
                # Exclude endpoints indistinguishable from the visible sleeve annulus.
                # The calibrated open corridor remains available for a real distal tip.
                delta = point-np.asarray(frame['bore_center'])
                axial = float(delta @ axis)
                clearance = frame['bore_radial_clearance_m']
                radius = float(np.linalg.norm(delta-axial*axis))
                if (abs(axial) <= frame['bore_half_thickness_m']+.008
                        and clearance < radius < clearance+.011):
                    if row is not None:
                        row['reject'] = 'rim_ambiguity'
                    reasons[kind] = 'rim_ambiguity'
                    counts['rim_ambiguity'] = counts.get('rim_ambiguity', 0)+1
                    continue
            medium = bool(tr_active and row is not None and row.get('medium'))
            if medium:
                # Allow only one floating-point step at the physical ceiling.
                ceiling = math.nextafter(span, math.inf)
                if chord>ceiling or frame.get('tracking_paused') or frame.get('retreating'):
                    row['reject'] = 'overlength' if chord>ceiling else 'tracking_suspended'
                    continue
            if row is not None and (row['strong'] or medium):
                estimate = self._verify_local(tick, point, grip, rot, row, horizon)
                if estimate is not None:
                    diff = float(np.linalg.norm(estimate-proposal_tip))
                    row['beam_error_m'] = diff
                    if ((medium and not candidate_floor<=np.linalg.norm(estimate-grip)<=ceiling)
                            or not tabletop_override_supported(estimate,grip,span,diff)):
                        row['reject'] = 'overlength_override'
                        reasons[kind] = 'overlength_override'
                        continue
                    if optical is not None and self.local_reference and np.linalg.norm(estimate-optical) > .006:
                        row['reject'] = 'optical_conflict'
                        continue
                    validated.append((row['cost'], estimate, diff, row))
                    continue
            if tr_active and row is not None and not row['strong']:
                # Never bypass the four-frame motion test through the
                # generic three-frame association used for global stereo.
                row['reject'] = 'insufficient_motion' if medium else 'insufficient_evidence'
                reasons[kind] = row['reject']
                continue
            if row is not None and row is not pairs[0]:
                row['reject'] = 'insufficient_support'
                continue
            match = self._coherent(tick, kind, point, grip, rot, horizon=horizon, counts=counts)
            if match is None:
                reasons[kind] = 'insufficient_fk_support'
                continue
            target, moving = match
            diff = float(np.linalg.norm(target-proposal_tip))
            # A moving, independently paired landmark can reacquire when the
            # beam itself is biased. Registration at the mouth still requires 8 mm.
            limit = .008
            if row is not None:
                row['beam_error_m'] = diff
            # Test against an independent prior, never against an output
            # that has moved towards this unconfirmed candidate.
            if (not np.isfinite(diff) or diff > limit or (optical is not None and np.linalg.norm(target-optical) > .006)
                    or np.linalg.norm(point-target) > .003):
                reasons[kind] = 'tip_innovation'
                if row is not None:
                    row['reject'] = 'tip_innovation'
                self.pending_candidate = (kind, diff)
                continue
            if moving:
                matches.append((kind, target, diff))
        verified = False
        if validated:
            # Medium evidence cannot displace an established strong pair.
            strong = [item for item in validated if item[3]['strong']]
            contenders = strong or validated
            score, value, error, winner = min(contenders, key=lambda item: item[0])
            if any(cost <= score+.18 and np.linalg.norm(other-value) > .004
                   for cost, other, _, _ in contenders):
                reasons['local_stereo'] = 'ambiguous_motion'
                matches.clear()
            else:
                matches = [('local_stereo', value, error)]
                verified = True
                audit['local_observation_m'] = winner['corrected_m']
                if tr_active and not frame.get('tracking_paused'):
                    audit['local_evidence_tier'] = 'strong' if winner['strong'] else 'medium'
                    if winner.get('medium'):
                        self.medium_pose = grip.copy(), rot.copy()
                reasons.pop('local_stereo', None)
        if self.local_reference and not verified and tick-self.belief.verified_tick <= 6:
            matches.clear()
        if frame.get('tracking_paused'):
            # Keep the candidate baselines, without renewing an optical lease.
            matches.clear()
            verified = False
        audit['candidate_rejections'] = reasons
        source, target = 'bounded_beam', candidate[-1]
        if matches:
            source, target, diff = min(matches, key=lambda item: item[2])
            self.last_optical = tick
            self.local_reference = verified
            self.trusted_ref = rot.T @ (target-grip)
            self.moving_match[source] = tick, self.trusted_ref.copy()
            audit.update(stereo_innovation_m=diff, associated_tip_m=target.tolist())
        elif optical is not None:
            age = tick-self.last_optical
            weight = np.clip((24-age)/16., 0., 1.)
            target = candidate[-1]+weight*(optical-candidate[-1])
            source = 'distal_fk_hold' if age <= 8 else 'optical_decay'
        else:
            audit['tracking_rejection'] = 'no_coherent_stereo'
        shift = target-reference
        output = reference+shift*min(1., .0025/max(np.linalg.norm(shift), 1.e-10))
        if self.tip is not None and np.linalg.norm(grip-root) < .001:
            motion = output-self.tip
            output = self.tip+motion*min(1., .0045/max(np.linalg.norm(motion), 1.e-10))
        self.tip = output
        age = tick-self.last_optical if self.last_optical >= 0 else None
        slewing = bool(np.linalg.norm(self.tip-target) > .001)
        conflict = (reset or frame.get('tracking_paused') or frame.get('retreating')
                    or reasons.get('local_stereo') == 'ambiguous_motion'
                    or (not verified and any(r.get('reject') == 'optical_conflict' for r in pairs)))
        live = self.belief.update(tick, verified, fault='discontinuity' if conflict else None)
        trusted = (self.optical_live(tick) and not conflict and not slewing and
                   ((live and self.local_reference) or
                    (not self.local_reference and age == 0 and np.linalg.norm(self.tip-proposal_tip) <= .008)))
        audit.update(slewing=slewing, local_validated=verified, continuation=bool(live and not verified),
                     verified_local=bool(trusted and self.local_reference and live),
                     tracking_paused=bool(frame.get('tracking_paused', False)))
        if 'bore_center' in frame:
            d = self.tip-np.asarray(frame['bore_center'])
            audit['bore_radial_vector_m'] = (d-axis*(d @ axis)).tolist()
        audit.update(trusted=bool(trusted), optical_age=age, source=source,
                     reference_live=self.optical_live(tick), pending=self.pending_candidate,
                     reset_innovation_mm=float(1000.*np.linalg.norm(shift)) if reset else None,
                     output_innovation_mm=float(1000.*np.linalg.norm(self.tip-reference)),
                     tracked_tip_m=self.tip.tolist())
        return candidate+np.linspace(0., 1., len(candidate))[:, None]*(self.tip-candidate[-1]), source
