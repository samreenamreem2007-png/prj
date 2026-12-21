"""Plotly chart helpers: one consistent, clean style for every chart in the app."""
import plotly.express as px
import plotly.graph_objects as go

TEAL = "#0F766E"
TEAL_FILL = "rgba(20, 184, 166, 0.15)"
INK, MUTED, GRID = "#12302D", "#5B7A76", "#E3EFEC"
TEAL_SCALE = ["#F0FAF8", "#B8E3DB", "#5FC2B2", "#14998A", "#0F766E", "#0B4F4A"]
CONFIG = {"displayModeBar": False}


def _style(fig, title, height):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=INK)),
        height=height,
        margin=dict(l=4, r=12, t=44 if title else 8, b=4),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK)),
        showlegend=False,
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED), title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), title=None)
    return fig


def bar(df, x, y, title="", height=320, horizontal=False, percent=False):
    """Single-series bar chart with value labels. x = category, y = value."""
    fmt = ".0%" if percent else ","
    if horizontal:
        fig = px.bar(df, x=y, y=x, orientation="h")
        value, category = "x", "y"
    else:
        fig = px.bar(df, x=x, y=y)
        value, category = "y", "x"
    fig.update_traces(
        marker_color=TEAL,
        marker_cornerradius=4,
        texttemplate=f"%{{{value}:{fmt}}}",
        textposition="outside",
        cliponaxis=False,
        textfont=dict(color=INK),
        hovertemplate=f"<b>%{{{category}}}</b><br>{y}: %{{{value}:{fmt}}}<extra></extra>",
    )
    _style(fig, title, height)
    value_axis = fig.update_xaxes if horizontal else fig.update_yaxes
    if percent:
        value_axis(tickformat=".0%", range=[0, 1.15])
    if horizontal:
        fig.update_yaxes(categoryorder="total ascending", gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
    return fig


def confidence_line(values, threshold, height=220):
    """Live confidence over the last frames, with the acceptance threshold."""
    fig = go.Figure(go.Scatter(
        x=list(range(1 - len(values), 1)), y=values, mode="lines",
        line=dict(color=TEAL, width=2), fill="tozeroy", fillcolor=TEAL_FILL,
        hovertemplate="Confidence %{y:.0%}<extra></extra>",
    ))
    fig.add_hline(y=threshold, line=dict(color=MUTED, dash="dash", width=1),
                  annotation_text=f"threshold {threshold:.0%}",
                  annotation_position="top left", annotation_font_color=MUTED)
    _style(fig, "Confidence (last few seconds)", height)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
    fig.update_xaxes(showticklabels=False)
    return fig


def confusion(matrix, labels, height=420):
    """Confusion matrix heatmap: one-hue sequential scale, counts in the cells."""
    fig = px.imshow(matrix, x=labels, y=labels, text_auto=True, aspect="auto",
                    color_continuous_scale=TEAL_SCALE)
    fig.update_traces(xgap=2, ygap=2,
                      hovertemplate="Actual <b>%{y}</b> → predicted <b>%{x}</b>: %{z}<extra></extra>")
    _style(fig, "Confusion matrix (unseen session)", height)
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title="Predicted", side="bottom", title_font=dict(color=MUTED))
    fig.update_yaxes(title="Actual", showgrid=False, title_font=dict(color=MUTED))
    return fig
