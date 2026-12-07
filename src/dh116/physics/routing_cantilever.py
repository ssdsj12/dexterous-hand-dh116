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
