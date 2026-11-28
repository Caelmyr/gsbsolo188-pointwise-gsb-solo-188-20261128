"""Independent screen coating surface and stock condition measurements."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame,rgb_lab
from .cover import share,summaries
from .spatial import read_polygon
from .optical_witness import box_for,box_members,checked_box,same_grid
from .values import InputError,integer,rounded,value_range


def limit(options):
    return value_range(options.get("coating_light_floor",.48),"Bright screen coating light",0.,1.)


def patch_summary(lux,valid,scope,cutoff):
    values=lux[scope&valid]
    if len(values):
        q10,q50,q90=np.percentile(values,[10,50,90])
        typical,spread=rounded(q50,7),rounded(q90-q10,7)
    else:
        typical=spread=None
    return {"stock_pixels":int(scope.sum()),"observed_pixels":len(values),
            "original_coverage":share(len(values),scope.sum()),"bright_sites":int((values>=cutoff).sum()),
            "typical_light":typical,"central_light_span":spread}


def stock_patch(frame,options,bounds,title,save=False):
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    measured=scope&valid
    cutoff=limit(options)
    report={"title":title,"annotation":outline,"statistics":patch_summary(lux,valid,scope,cutoff),
            "legend":"Reads actual reflected light from a marked area of screen coating."}
    if save:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"coating_light_floor":cutoff}
    return report,{"main":np.where(measured,lux,np.nan),"support":measured,
                   "selection":measured&(lux>=cutoff),"uncertain":scope&~valid}


def coating_ledger(frame,options):
    return stock_patch(frame,options,box_for(frame,options),"Screen coating ledger",True)


def coating_repeat(frame,options):
    guide=options.get("coating_finding")
    if guide is None:
        return stock_patch(frame,options,box_for(frame,options),"Screen coating repeat")
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Measure the same original screen coating grid.")
    return stock_patch(frame,guide,checked_box(frame,guide.get("bounds_xyxy")),"Screen coating repeat")


def coating_bands(frame,options):
    bounds=box_for(frame,options)
    scope,outline=box_members(frame.shape,bounds)
    lux,valid=luminance_from_frame(frame)
    cutoff=limit(options)
    left,top,right,bottom=bounds
    stride=integer(options.get("band_px",10),"Original screen coating strip height",1,100)
    table=[]
    for y in range(top,bottom+1,stride):
        stop=min(bottom+1,y+stride)
        sample=np.s_[y:stop,left:right+1]
        table.append({"first_original_row":y,"last_original_row":stop-1,
                      **patch_summary(lux[sample],valid[sample],scope[sample],cutoff)})
    actual=scope&valid
    return {
        "title":"Native screen coating bands","annotation":outline,"bands":table,
        "statistics":{"native_bands":len(table),"observed_pixels":int(actual.sum())},
        "legend":"Reports fixed original bands without substituting plate colors for missing sites.",
    },{"main":np.where(actual,lux,np.nan),"support":actual,"selection":actual&(lux>=cutoff)}


def coating_spots(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    lux,valid=luminance_from_frame(frame)
    actual=scope&valid
    cutoff=value_range(options.get("dark_floor",.23),"Original upper dark mark light",0.,1.)
    marked=actual&(lux<=cutoff)
    groups,n=label(marked)
    threshold=integer(options.get("minimum_pixels",6),"Minimum measured plate mark area",1,16000)
    items=summaries(groups,lux,frame.metadata.mm_per_pixel,threshold,120)
    return {"title":"Native screen coating marks","annotation":outline.tolist(),"components":items,
        "statistics":{"observed_pixels":int(actual.sum()),"dark_coating_sites":int(marked.sum()),
                      "observed_groups":n,"listed_groups":len(items)},
        "legend":"Measures original dark markings separately from unavailable photo evidence."}, {
        "main":np.where(actual,lux,np.nan),"support":actual,
        "selection":np.isin(groups,[item["patch"] for item in items]),"uncertain":scope&~valid}


def coating_cells(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    actual=scope&frame.valid
    lab=rgb_lab(frame.rgb)
    step=integer(options.get("cell_px",14),"Width of each original screen coating cell",3,120)
    plane=np.full(frame.shape,np.nan)
    values=[]
    for y in range(0,frame.shape[0],step):
        for x in range(0,frame.shape[1],step):
            patch=np.s_[y:y+step,x:x+step]
            keep=actual[patch]
            measured=lab[patch][keep]
            if not len(measured):
                continue
            color=np.median(measured,axis=0)
            plane[patch][keep]=color[0]
            values.append({"original_x":x,"original_y":y,"observed_sites":len(measured),
                           "median_lab":[rounded(value,7) for value in color]})
    return {
        "title":"Native screen coating color cells","annotation":outline.tolist(),"cells":values,
        "statistics":{"coating_cells":len(values),"observed_pixels":int(actual.sum())},
        "legend":"Reads fixed cell colors from actual supported screen coating pixels."}, {
        "main":plane,"support":actual,"selection":actual}


def coating_change(first,second,options):
    same_grid(first,second)
    outline,scope=read_polygon(options.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    actual=scope&va&vb
    shift=np.where(actual,b-a,np.nan)
    cutoff=value_range(options.get("coating_change_limit",.09),"Minimum screen coating light change",.001,1.)
    gain=actual&(shift>=cutoff)
    loss=actual&(shift<=-cutoff)
    return {
        "title":"Paired screen coating change","annotation":outline.tolist(),
        "statistics":{"same_original_sites":int(actual.sum()),"original_coverage":share(actual.sum(),scope.sum()),
                      "brighter_sites":int(gain.sum()),"darker_sites":int(loss.sum()),
                      "mean_light_change":rounded(shift[actual].mean(),7) if actual.any() else None},
        "legend":"Provides the signed light change from two independently measured original plate images.",
    },{"main":shift,"support":actual,"selection":gain,"unusual":loss,"uncertain":scope&~actual}
