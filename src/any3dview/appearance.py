"""Immutable retained scalar appearance; generic display interpolation only."""
from dataclasses import dataclass
import math
import re
import numpy as np

_UNSET=object()
@dataclass(frozen=True,slots=True)
class MeshAppearance:
    scalar_range: tuple[float,float] | None=None
    colormap: tuple[tuple[float,str],...] | None=None

def validated_appearance(scalar_range=None,colormap=None):
    if scalar_range is not None:
        if len(scalar_range)!=2 or any(isinstance(v,(bool,np.bool_)) for v in scalar_range):raise ValueError('scalar_range requires two finite ordered values')
        scalar_range=tuple(float(v) for v in scalar_range)
        if not all(math.isfinite(v) for v in scalar_range) or scalar_range[0]>scalar_range[1]:raise ValueError('scalar_range requires two finite ordered values')
    if colormap is not None:
        stops=[]
        for position,color in colormap:
            if isinstance(position,(bool,np.bool_)):raise ValueError('colormap positions require finite0..1 values')
            position=float(position)
            if not math.isfinite(position) or not 0<=position<=1 or (stops and position<stops[-1][0]):raise ValueError('colormap positions must be ordered within0..1')
            if not isinstance(color,str) or not re.fullmatch(r'#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?',color):raise ValueError('colormap colors must be RGB hex')
            color=color.lower()
            if len(color)==4:color='#'+''.join(c*2 for c in color[1:])
            stops.append((position,color))
        if not stops:raise ValueError('colormap requires at least one stop')
        colormap=tuple(stops)
    return MeshAppearance(scalar_range,colormap)

def scalar_color(value,minimum,maximum,colormap=None):
    if colormap is None:
        from .core import _interpolate_thickness_color
        return _interpolate_thickness_color(value,minimum,maximum)
    t=min(1.,max(0.,(float(value)-minimum)/max(1e-20,maximum-minimum)))
    positions=[p for p,_ in colormap]
    colors=np.array([[int(c[j:j+2],16) for j in (1,3,5)] for _,c in colormap],dtype=float)
    rgb=[int(round(float(np.interp(t,positions,colors[:,i])))) for i in range(3)]
    return '#'+''.join(f'{c:02x}' for c in rgb)

_LINE_COLOR_STEP=12

def _line_bands(stops,active):
    """Positions 0..1 between which a palette changes by at most ``_LINE_COLOR_STEP`` of 255 levels, and its stops."""
    from .core import _EPS,parse_color
    edges=[0.,1.]
    for index,((p,first),(q,last)) in enumerate(zip(stops,stops[1:])):
        changes=[abs(a-b) for a,b in zip(parse_color(first) or (0,0,0),parse_color(last) or (0,0,0))]
        edges.extend(np.linspace(p,q,max(1,math.ceil(max(changes)/_LINE_COLOR_STEP))+1))
        if active and index==0:
            # The active colour scale continues its first slope below its first stop, until each channel is at 0 or 255.
            steps=np.arange(1,math.ceil(255/_LINE_COLOR_STEP)+1)*_LINE_COLOR_STEP*max(_EPS,q-p)
            edges.extend(t for change in changes if change for t in p-steps/change if t>0.)
    edges.extend(p for p,_ in stops)
    return np.unique(np.asarray(edges,dtype=float))

def scalar_line_pieces(start,end,minimum,maximum,colormap=None):
    """Colours of a field interpolated linearly along lines, as constant-colour pieces.

    ``start`` and ``end`` hold the end values of each line.  Returns ``(line,low,high,colors)`` with one entry per piece, in
    order along each line: the line's index, the piece's positions 0..1 along it and its colour.  A piece never crosses a
    colour stop, and the exact colours in it differ from its own by at most about 6 of 255 levels.  A line with an end
    that has no finite value is one piece with the colour ``None``.
    """
    from . import core
    start,end=np.asarray(start,dtype=float),np.asarray(end,dtype=float)
    edges=_line_bands(core._active_color_stops if colormap is None else colormap,colormap is None)
    # Band 0 and the last band are the values outside the range, which keep the end colours.
    middles=np.concatenate(([0.],0.5*(edges[1:]+edges[:-1]),[1.]))
    palette=[scalar_color(t,0.,1.,colormap) for t in middles]
    finite=np.isfinite(start)&np.isfinite(end)
    if colormap is None and maximum<=minimum+core._EPS:
        # The same convention as scalar_color for a range without extent.
        a=b=np.full(len(start),0.5)
    else:
        span=max(1e-20,maximum-minimum)
        a,b=(np.where(finite,(np.where(finite,v,minimum)-minimum)/span,0.) for v in (start,end))
    # The band edges strictly inside each line, taken in the line's own direction.
    lowest=np.searchsorted(edges,np.minimum(a,b),side='right')
    inner=np.maximum(np.searchsorted(edges,np.maximum(a,b),side='left')-lowest,0)
    line=np.repeat(np.arange(len(start)),inner+1)
    step=np.arange(len(line))-np.repeat(np.cumsum(inner+1)-(inner+1),inner+1)
    rising=(b>=a)[line];count=inner[line]
    slope=np.where(b==a,1.,b-a)[line]
    def cut(k):
        index=np.where(rising,k-1,count-k)+lowest[line]
        inside=(k>0)&(k<=count)
        position=(edges[np.where(inside,index,0)]-a[line])/slope
        return np.where(inside,np.clip(position,0.,1.),np.where(k>0,1.,0.))
    low,high=cut(step),cut(step+1)
    band=np.searchsorted(edges,a[line]+0.5*(low+high)*(b-a)[line],side='right')
    # An end that lies on a band edge can leave a piece of rounding error only.
    keep=high-low>1e-9
    line,low,high,band=line[keep],low[keep],high[keep],band[keep]
    return line,low,high,[palette[k] if ok else None for k,ok in zip(band.tolist(),finite[line].tolist())]

def palette_data(colormap=None):
    # Same fixed256-entry LUT as the existing renderer, retainingendpoint clamp.
    colors=[scalar_color(i/255.,0.,1.,colormap) for i in range(256)]
    return np.asarray([[int(c[j:j+2],16)/255. for j in (1,3,5)] for c in colors],dtype=np.float32).tobytes()
