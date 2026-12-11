"""Small free-end beam tracker driven by FK, online EI and two calibrated images."""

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
        score -= (.060 if dark else .032)*np.sum((params[:,:2]/_MAX_ANGLES.astype(np.float32))**2,axis=1)
        score -= (.045 if dark else .018)*((params[:,2]-length)/.040)**2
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
    keep_threshold = .24 if dark else .20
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
    accepted = score >= (.18 if dark else .10)
    if not accepted:
        params = default
    return cantilever_curve(grip,direction(params),float(params[2]),base,ei_nm2,weight_per_m),params,accepted
