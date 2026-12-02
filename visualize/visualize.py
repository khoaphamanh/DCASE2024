"""Interactive exploration of the DCASE2024 Task 2 data with Panel and Plotly.

Four tabs:

* Overview: the dataset and attribute description images.
* Attribute table: the number of clips per machine, data, domain, condition
  and attribute (also saved as ``visualize/data_info.csv``).
* Attribute counts: bar charts of that table for one machine.
* Audio explorer: listen to a clip and plot its waveform and log-mel spectrogram.

Usage:
    python visualize/visualize.py                  # serve the app and open it in the browser
    python visualize/visualize.py --port 5007 --no-show
    panel serve visualize/visualize.py --show      # same app, served by Panel
"""

import argparse
import os
import sys

import librosa
import numpy as np
import pandas as pd
import panel as pn
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.io import wavfile

VISUALIZE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(VISUALIZE_DIR))
from data.download_data import DATA_ROOT, download_develop_data  # noqa: E402

TYPE_DATA = ["train", "test"]
DOMAINS = ["source", "target"]
CONDITIONS = ["normal", "anomaly"]
BAR_ROWS = [("train", "normal"), ("test", "normal"), ("test", "anomaly")]  # one colour per row
PATH_DATA_INFO = os.path.join(VISUALIZE_DIR, "data_info.csv")
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

# chart colours for the light ("default") and dark template theme
THEMES = {
    "default": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink_secondary": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#00b894", "#f47230"],
        "sequential": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_secondary": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": ["#338ced", "#00a888", "#e76624"],
        "sequential": ["#0e3d7e", "#1757ac", "#2370cd", "#519ced", "#b6d5f8"],
    },
}

pn.extension("plotly", "tabulator", sizing_mode="stretch_width")


def dataset_path(data_root=DATA_ROOT, data_name="develop"):
    """Return the dataset folder, downloading the development data if it is missing."""
    if data_name == "develop":
        return download_develop_data(data_root=data_root, data_name=data_name)
    return os.path.join(data_root, data_name)


@pn.cache
def clip_table(path_data):
    """Return one row per ``.wav`` clip, parsed from its file name.

    File names look like ``section_00_<domain>_<data>_<condition>_<index>_<attributes>.wav``.

    Returns:
        pandas.DataFrame: Columns ``Machine``, ``Data``, ``Domain``, ``Condition``,
        ``Index``, ``Attributes`` and ``Path``. The first four are ordered categoricals.
    """
    machines = sorted(
        (m for m in os.listdir(path_data) if os.path.isdir(os.path.join(path_data, m, "train"))),
        key=str.lower,
    )
    rows = []
    for machine in machines:
        for data in TYPE_DATA:
            path_type = os.path.join(path_data, machine, data)
            for name in sorted(f for f in os.listdir(path_type) if f.endswith(".wav")):
                parts = os.path.splitext(name)[0].split("_")
                attributes = "_".join(parts[6:]) or "noAttribute"
                rows.append([machine, data, parts[2], parts[4], parts[5], attributes, os.path.join(path_type, name)])

    clips = pd.DataFrame(rows, columns=["Machine", "Data", "Domain", "Condition", "Index", "Attributes", "Path"])
    for column, order in [("Machine", machines), ("Data", TYPE_DATA), ("Domain", DOMAINS), ("Condition", CONDITIONS)]:
        clips[column] = pd.Categorical(clips[column], categories=order, ordered=True)
    return clips


@pn.cache
def attribute_counts(path_data):
    """Return the number of clips per machine, data, domain, condition and attribute.

    The table is also saved to ``visualize/data_info.csv``.

    Returns:
        pandas.DataFrame: Columns ``Machine``, ``Data``, ``Domain``, ``Condition``,
        ``Attributes`` and ``Counts``.
    """
    keys = ["Machine", "Data", "Domain", "Condition", "Attributes"]
    counts = clip_table(path_data).groupby(keys, observed=True).size().rename("Counts").reset_index()
    counts.to_csv(PATH_DATA_INFO, index=False)
    return counts


@pn.cache(max_items=16)
def read_clip(path):
    """Return the sampling rate and samples (float32) of a ``.wav`` file."""
    fs, ts = wavfile.read(path)
    return fs, ts.astype(np.float32)


def theme_colors():
    """Return the chart colours of the current session's template theme."""
    return THEMES["dark" if pn.config.theme == "dark" else "default"]


def style_figure(fig, colors, height):
    """Apply the shared layout: surface, inks, hairline grid and no legend."""
    fig.update_layout(
        template="none",
        height=height,
        paper_bgcolor=colors["surface"],
        plot_bgcolor=colors["surface"],
        font=dict(family=FONT, size=12, color=colors["ink_secondary"]),
        title_font=dict(color=colors["ink"], size=15),
        hoverlabel=dict(bgcolor=colors["surface"], bordercolor=colors["axis"], font_color=colors["ink"]),
        margin=dict(l=70, r=30, t=60, b=50),
        showlegend=False,
    )
    axes = dict(
        gridcolor=colors["grid"], gridwidth=1, linecolor=colors["axis"], zeroline=False, showline=True, automargin=True
    )
    fig.update_xaxes(**axes)
    fig.update_yaxes(**axes)
    fig.update_annotations(font=dict(color=colors["ink"], size=13))
    return fig


def attribute_figure(counts, machine, colors):
    """Return horizontal bar charts of the clips per attribute of one machine.

    Rows are train normal, test normal and test anomaly; columns are the
    source and target domain.
    """
    counts = counts[counts["Machine"] == machine]
    groups = {
        (data, domain, condition): counts[
            (counts["Data"] == data) & (counts["Domain"] == domain) & (counts["Condition"] == condition)
        ]
        for data, condition in BAR_ROWS
        for domain in DOMAINS
    }
    titles = [f"{data.capitalize()} · {domain} · {condition}" for data, condition in BAR_ROWS for domain in DOMAINS]
    n_bars = max(len(group) for group in groups.values())
    plot_height = max(n_bars * 26, 60)  # pixels of one panel
    row_height = plot_height + 70

    fig = make_subplots(
        rows=len(BAR_ROWS),
        cols=len(DOMAINS),
        subplot_titles=titles,
        horizontal_spacing=0.22,
        vertical_spacing=70 / (row_height * len(BAR_ROWS)),
    )
    for row, (data, condition) in enumerate(BAR_ROWS, start=1):
        for col, domain in enumerate(DOMAINS, start=1):
            group = groups[(data, domain, condition)]
            fig.add_trace(
                go.Bar(
                    x=group["Counts"],
                    y=group["Attributes"],
                    orientation="h",
                    width=min(0.75, 24 * max(len(group), 1) / plot_height),  # bars at most 24 px thick
                    marker=dict(color=colors["series"][row - 1], cornerradius=4),
                    text=group["Counts"],
                    textposition="outside",
                    textfont=dict(color=colors["ink"]),
                    cliponaxis=False,
                    hovertemplate="%{y}<br>%{x} clips<extra></extra>",
                ),
                row=row,
                col=col,
            )
            x_max = group["Counts"].max() if len(group) else 1
            fig.update_xaxes(range=[0, x_max * 1.15], dtick=1 if x_max <= 5 else None, row=row, col=col)
            fig.update_yaxes(autorange="reversed", type="category", showgrid=False, row=row, col=col)

    fig.update_xaxes(title_text="Clips", row=len(BAR_ROWS))
    fig.update_layout(title=f"Clips per attribute: {machine}", bargap=0.25)
    return style_figure(fig, colors, height=row_height * len(BAR_ROWS) + 80)


def waveform_figure(fs, ts, title, colors):
    """Return the waveform of a clip."""
    time = np.arange(len(ts)) / fs
    fig = go.Figure(
        go.Scattergl(
            x=time,
            y=ts,
            mode="lines",
            line=dict(color=colors["series"][0], width=1),
            hovertemplate="%{x:.3f} s<br>%{y:.0f}<extra></extra>",
        )
    )
    fig.update_layout(title=title, xaxis_title="Time (s)", yaxis_title="Amplitude")
    return style_figure(fig, colors, height=340)


def melspectrogram_figure(fs, ts, window_size, hop_size, n_mels, db, colors):
    """Return the (log-)mel spectrogram of a clip.

    Args:
        fs (int): Sampling rate in Hz.
        ts (np.ndarray): Samples.
        window_size (int): FFT window length in samples.
        hop_size (int): Hop length in samples.
        n_mels (int): Number of mel bands.
        db (bool): Convert the power to decibels.
        colors (dict): Chart colours.
    """
    ms = librosa.feature.melspectrogram(y=ts, sr=fs, n_fft=window_size, hop_length=hop_size, n_mels=n_mels)
    if db:
        ms = librosa.power_to_db(ms)
    time = librosa.frames_to_time(np.arange(ms.shape[1]), sr=fs, hop_length=hop_size)
    mel_f = librosa.mel_frequencies(n_mels=n_mels, fmin=0, fmax=fs / 2)

    sequential = colors["sequential"]
    colorscale = [[i / (len(sequential) - 1), c] for i, c in enumerate(sequential)]
    unit = "dB" if db else "Power"
    fig = go.Figure(
        go.Heatmap(
            z=ms,
            x=time,
            y=np.arange(n_mels),
            colorscale=colorscale,
            colorbar=dict(title=dict(text=unit), outlinewidth=0),
            hovertemplate=f"%{{x:.2f}} s<br>mel band %{{y}}<br>%{{z:.1f}} {unit}<extra></extra>",
        )
    )
    # mel bands are evenly spaced on the mel scale, label them in Hz
    ticks = np.unique(np.linspace(0, n_mels - 1, 9).round().astype(int)).tolist()
    fig.update_yaxes(
        tickmode="array", tickvals=ticks, ticktext=[f"{mel_f[i]:.0f}" for i in ticks], showgrid=False
    )
    fig.update_xaxes(showgrid=False)
    fig.update_layout(
        title=f"{'Log-mel' if db else 'Mel'} spectrogram", xaxis_title="Time (s)", yaxis_title="Frequency (Hz)"
    )
    return style_figure(fig, colors, height=420)


def plotly_pane(fig):
    """Wrap a figure in a Panel pane."""
    return pn.pane.Plotly(fig, config={"displaylogo": False, "responsive": True})


def set_options(select, options):
    """Set the options of a select widget, keeping its value if it is still an option."""
    values = list(options.values()) if isinstance(options, dict) else list(options)
    value = select.value if select.value in values else next(iter(values), None)
    select.param.update(options=options, value=value)


def overview_tab():
    """Images describing the dataset and the machine attributes."""
    return pn.Column(
        pn.pane.PNG(os.path.join(VISUALIZE_DIR, "data_img.png"), sizing_mode="scale_width", max_width=1100),
        pn.pane.PNG(os.path.join(VISUALIZE_DIR, "attributes.png"), sizing_mode="scale_width", max_width=1100),
        name="Overview",
    )


def table_tab(counts):
    """Filterable table of the clip counts per attribute."""
    table = pn.widgets.Tabulator(
        counts,
        show_index=False,
        disabled=True,
        header_filters=True,
        pagination="local",
        page_size=30,
        layout="fit_data_stretch",
    )
    note = pn.pane.Markdown(f"{len(counts)} rows, saved to `visualize/data_info.csv`. Filter with the column headers.")
    return pn.Column(note, table, name="Attribute table")


def counts_tab(counts, colors):
    """Bar charts of the clip counts per attribute for the selected machine."""
    machine = pn.widgets.Select(name="Machine", options=list(counts["Machine"].cat.categories), width=220)
    figure = pn.bind(lambda m: plotly_pane(attribute_figure(counts, m, colors)), machine)
    return pn.Column(pn.Row(machine, sizing_mode="fixed"), figure, name="Attribute counts")


def explorer_tab(clips, colors):
    """Pick a clip, listen to it and plot its waveform and log-mel spectrogram."""
    machine = pn.widgets.Select(name="Machine", options=list(clips["Machine"].cat.categories))
    data = pn.widgets.Select(name="Data", options=TYPE_DATA)
    domain = pn.widgets.Select(name="Domain", options=DOMAINS)
    condition = pn.widgets.Select(name="Condition", options=["normal"])
    attribute = pn.widgets.Select(name="Attribute")
    clip = pn.widgets.Select(name="Clip")

    n_mels = pn.widgets.Select(name="Mel bands", options=[64, 128, 256, 512], value=128)
    window_size = pn.widgets.IntSlider(name="Window size", start=80, end=8000, step=80, value=400)
    hop_size = pn.widgets.IntSlider(name="Hop size", start=40, end=4000, step=40, value=160)
    db = pn.widgets.Checkbox(name="Decibel scale", value=True)

    def selected(with_attribute=False):
        mask = (
            (clips["Machine"] == machine.value)
            & (clips["Data"] == data.value)
            & (clips["Domain"] == domain.value)
            & (clips["Condition"] == condition.value)
        )
        if with_attribute:
            mask &= clips["Attributes"] == attribute.value
        return clips[mask]

    # the selections depend on each other: data -> condition -> attribute -> clip
    def sync_conditions(event):
        set_options(condition, ["normal"] if event.new == "train" else CONDITIONS)

    def sync_clips(*_):
        group = selected(with_attribute=True)
        set_options(clip, dict(zip(group["Index"], group["Path"])))

    def sync_attributes(*_):
        set_options(attribute, sorted(selected()["Attributes"].unique()))
        sync_clips()

    data.param.watch(sync_conditions, "value")
    for widget in (machine, data, domain, condition):
        widget.param.watch(sync_attributes, "value")
    attribute.param.watch(sync_clips, "value")
    sync_attributes()

    def clip_view(path):
        if not path:
            return pn.pane.Markdown("No clip for this selection.")
        fs, ts = read_clip(path)
        name = os.path.basename(path)
        info = pn.pane.Markdown(
            f"**{name}**  \nSampling rate {fs} Hz · duration {len(ts) / fs:.2f} s · `{path}`"
        )
        audio = pn.pane.Audio(path, name="Audio", sizing_mode="stretch_width")
        return pn.Column(info, audio, plotly_pane(waveform_figure(fs, ts, "Waveform", colors)))

    def spectrogram_view(path, window_size, hop_size, n_mels, db):
        if not path:
            return None
        fs, ts = read_clip(path)
        return plotly_pane(melspectrogram_figure(fs, ts, window_size, hop_size, n_mels, db, colors))

    return pn.Column(
        pn.Row(machine, data, domain, condition, attribute, clip),
        pn.bind(clip_view, clip),
        pn.Row(n_mels, window_size, hop_size, db),
        pn.bind(spectrogram_view, clip, window_size, hop_size, n_mels, db),
        name="Audio explorer",
    )


def create_app(path_data):
    """Build the app for one browser session."""
    colors = theme_colors()
    clips = clip_table(path_data)
    counts = attribute_counts(path_data)

    tabs = pn.Tabs(
        overview_tab(),
        table_tab(counts),
        counts_tab(counts, colors),
        explorer_tab(clips, colors),
        dynamic=True,
    )
    return pn.template.FastListTemplate(
        title="DCASE2024 Task 2: development data",
        main=[tabs],
        accent=colors["series"][0],
        main_layout=None,
    )


def parse_args():
    """Parse the command line arguments."""
    parser = argparse.ArgumentParser(description="Explore the DCASE2024 Task 2 data in the browser.")
    parser.add_argument("--data-name", default="develop", help="dataset folder name")
    parser.add_argument("--data-root", default=DATA_ROOT, help="directory holding the dataset folder")
    parser.add_argument("--port", type=int, default=5006, help="port of the app")
    parser.add_argument("--no-show", action="store_true", help="do not open the browser")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    path = dataset_path(args.data_root, args.data_name)
    pn.serve(lambda: create_app(path), port=args.port, show=not args.no_show, title="DCASE2024 data")
elif __name__.startswith("bokeh"):  # panel serve visualize/visualize.py
    args = parse_args()
    create_app(dataset_path(args.data_root, args.data_name)).servable()
