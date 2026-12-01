"""A reusable scrolling multi-channel plot widget.

Channels are stacked in rows that share one scrolling time axis, and several
channels can share a row to overlay them on the same y-axis. Each channel
keeps a fixed-size ring buffer, so memory use is constant no matter how long
the window stays open.

Every row's x-axis is time, so the titles sit in boxes down the left-hand
side and only the bottom row prints tick values: rows then stack vertically
without each one spending height on a title and an axis caption.

    graph = RealtimeMultilineGraph(buffer_size=200)
    graph.add_channel("Channel 1", color="#FF0000")
    graph.add_channel("Channel 1b", color="#30D158", plot_with="Channel 1")
    graph.add_channel(
        "Channel 2",
        fill=("#2E5F8C", "#8A6420"),
        fill_labels=("TENSION", "COMPRESSION"),
    )
    ...
    graph.append({"Channel 1": 42.0, "Channel 1b": 7.5, "Channel 2": -1.3})
"""

from collections.abc import Mapping

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

pg.setConfigOptions(antialias=True)

DEFAULT_BACKGROUND = "#2B2B2B"
TITLE_BOX_FILL = "#353535"
TITLE_BOX_BORDER = "#5A5A5A"
TITLE_BOX_SUBTITLE = "#A8A8A8"  # the caption under a title, dimmer than it
Y_AXIS_WIDTH = 35  # px reserved for the left tick labels on every row


class TitleBox(pg.GraphicsWidget):
    """A boxed caption sitting to the left of a plot row.

    Keeping the title beside the plot rather than above it costs no vertical
    space, so rows stack tightly however many there are.
    """

    #: Horizontal space the insets in :meth:`paint` take out of the box,
    #: plus a pixel so a title measured at exactly this width is not elided.
    PADDING = 21

    #: How many lines the subtitle may wrap onto before it is cut short.
    MAX_SUBTITLE_LINES = 2

    def __init__(self, text: str, subtitle: str = "", width: int = 120, color="w"):
        super().__init__()
        self.text = text
        self.subtitle = subtitle
        self.color = color
        self.setBoxWidth(width)

        self.font = QtGui.QFont()
        self.font.setBold(True)
        self.font.setPointSize(12)

        self.subtitle_font = QtGui.QFont()
        self.subtitle_font.setPointSize(9)

        self._update_tooltip()

    def setText(self, text: str) -> None:
        self.text = text
        self._update_tooltip()
        self.update()

    def setSubtitle(self, subtitle: str) -> None:
        self.subtitle = subtitle
        self._update_tooltip()
        self.update()

    def _update_tooltip(self) -> None:
        self.setToolTip("\n".join(part for part in (self.text, self.subtitle) if part))

    def setBoxWidth(self, width: float) -> None:
        """Fix the box at `width` px, however wide its text is."""
        self.setMinimumWidth(width)
        self.setMaximumWidth(width)
        self.update()

    def textWidth(self) -> float:
        """The box width this title needs to be drawn in full."""
        advance = QtGui.QFontMetricsF(self.font).horizontalAdvance(self.text)
        return advance + self.PADDING

    def paint(self, painter: QtGui.QPainter, *args) -> None:
        rect = self.boundingRect().adjusted(4, 4, -4, -4)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        text_rect = rect.adjusted(6, 4, -6, -4)
        title_metrics = QtGui.QFontMetricsF(self.font)
        subtitle_metrics = QtGui.QFontMetricsF(self.subtitle_font)

        # The title always stays on one line: a wrapped title would need
        # height the row has not got, so anything too long for the box is
        # cut short with an ellipsis instead. The subtitle may wrap, up to
        # MAX_SUBTITLE_LINES. The full text of both is the tooltip.
        title = title_metrics.elidedText(
            self.text,
            QtCore.Qt.TextElideMode.ElideRight,
            text_rect.width(),
        )
        subtitle_lines = self._wrap(
            self.subtitle, subtitle_metrics, text_rect.width()
        )

        # Title and subtitle sit at the top of the box, so the title lines up
        # with the top of its plot however tall the row is.
        title_height = title_metrics.height()
        subtitle_height = subtitle_metrics.height()
        y = text_rect.top()

        flags = (
            QtCore.Qt.AlignmentFlag.AlignLeft
            | QtCore.Qt.AlignmentFlag.AlignTop
            | QtCore.Qt.TextFlag.TextSingleLine
        )

        painter.setPen(pg.mkPen(self.color))
        painter.setFont(self.font)
        painter.drawText(
            QtCore.QRectF(text_rect.left(), y, text_rect.width(), title_height),
            flags,
            title,
        )
        y += title_height

        painter.setPen(pg.mkPen(TITLE_BOX_SUBTITLE))
        painter.setFont(self.subtitle_font)
        for line in subtitle_lines:
            painter.drawText(
                QtCore.QRectF(text_rect.left(), y, text_rect.width(), subtitle_height),
                flags,
                line,
            )
            y += subtitle_height

    def _wrap(
        self, text: str, metrics: QtGui.QFontMetricsF, width: float
    ) -> list[str]:
        """Break `text` into at most MAX_SUBTITLE_LINES lines of `width` px.

        Greedy word wrapping; whatever will not fit on the last allowed line
        is elided, so the box never grows a third line.
        """
        if not text:
            return []

        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}" if current else word
            if current and metrics.horizontalAdvance(candidate) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)

        if len(lines) > self.MAX_SUBTITLE_LINES:
            overflow = " ".join(lines[self.MAX_SUBTITLE_LINES - 1 :])
            lines = lines[: self.MAX_SUBTITLE_LINES - 1] + [overflow]

        elide = QtCore.Qt.TextElideMode.ElideRight
        return [metrics.elidedText(line, elide, width) for line in lines]


class Channel:
    """One plotted signal: its ring buffer plus the items that draw it."""

    def __init__(
        self,
        row: PlotRow,
        name: str,
        buffer_size: int,
        color="w",
        width: int = 2,
        fill: tuple | None = None,
        fill_labels: tuple[str, str] | None = None,
        label: str | None = None,
    ):
        self.row = row
        self.name = name
        self.label = name if label is None else label
        self.plot = row.plot
        self.values = np.zeros(buffer_size)

        self.fill_above = self.fill_below = None
        if fill is not None:
            # Two fill items, each fed a half of the signal clamped at zero.
            # A single item takes one brush, so it could not change colour at
            # the baseline crossing.
            above, below = fill
            self.fill_above = self.plot.plot(
                pen=None, fillLevel=0, fillBrush=pg.mkBrush(above)
            )
            self.fill_below = self.plot.plot(
                pen=None, fillLevel=0, fillBrush=pg.mkBrush(below)
            )
            if fill_labels is not None:
                self._add_corner_labels(fill_labels, (above, below))

        self.line = self.plot.plot(pen=pg.mkPen(color, width=width))
        self.line.setZValue(1)  # keep traces above any fill

    def append(self, value: float) -> None:
        """Push one sample in, dropping the oldest."""
        self.extend(np.full(1, value, dtype=float))

    def extend(self, values: np.ndarray) -> None:
        """Push a block of samples in, dropping as many of the oldest.

        One array shift per block rather than per sample, so a fast source
        can be drained a frame's worth at a time.
        """
        keep = min(len(values), len(self.values))
        self.values = np.concatenate((self.values[keep:], values[-keep:]))

    def redraw(self, time: np.ndarray) -> None:
        """Update this channel's curves. The row handles y-scaling."""
        self.line.setData(time, self.values)
        if self.fill_above is not None:
            self.fill_above.setData(time, np.maximum(self.values, 0))
            self.fill_below.setData(time, np.minimum(self.values, 0))

    def clear(self) -> None:
        self.values[:] = 0

    def _add_corner_labels(self, texts, colors) -> None:
        """Pin captions to the top-left and bottom-left of this plot."""
        view_box = self.plot.getViewBox()
        self._label_top = pg.TextItem(texts[0], color=colors[0], anchor=(0, 0))
        self._label_bottom = pg.TextItem(texts[1], color=colors[1], anchor=(0, 1))

        font = QtGui.QFont()
        font.setBold(True)
        font.setPointSize(10)

        for label in (self._label_top, self._label_bottom):
            label.setFont(font)
            # Parenting to the ViewBox puts the item in pixel coordinates, so
            # the captions stay put while the data scrolls underneath.
            label.setParentItem(view_box)
        view_box.sigResized.connect(self._place_corner_labels)
        self._place_corner_labels()

    def _place_corner_labels(self) -> None:
        height = self.plot.getViewBox().boundingRect().height()
        self._label_top.setPos(8, 4)
        self._label_bottom.setPos(8, height - 4)


class PlotRow:
    """One plot and the channels drawn on it, sharing a y-axis."""

    def __init__(self, plot: pg.PlotItem, title_box: TitleBox):
        self.plot = plot
        self.title_box = title_box
        self.channels: list[Channel] = []
        self.center_zero = False
        self._legend = None

    def add(self, channel: Channel) -> None:
        self.channels.append(channel)
        if len(self.channels) > 1:
            # Overlaid lines need naming; a lone line does not.
            self._ensure_legend()
            self._legend.addItem(channel.line, channel.label)

    def _ensure_legend(self) -> None:
        if self._legend is None:
            self._legend = self.plot.addLegend(offset=(10, 5), labelTextColor="w")
            # The first channel predates the legend, so register it by hand:
            # only items created after addLegend() are picked up automatically.
            first = self.channels[0]
            self._legend.addItem(first.line, first.label)

    def rescale(self) -> None:
        """Range symmetrically around zero if any channel here asked for it.

        Done once per row rather than per channel so that overlaid lines
        cannot fight over the y-range; the widest one wins.
        """
        if not self.center_zero:
            return
        # Falls back to +/-1 while every buffer is flat, since a zero-height
        # range cannot be displayed.
        extent = max(float(np.max(np.abs(c.values))) for c in self.channels) or 1.0
        self.plot.setYRange(-extent, extent)


class RealtimeMultilineGraph(QtWidgets.QWidget):
    """A stack of x-linked scrolling plots holding one or more channels each.

    The widget owns the shared time buffer but not the clock: call
    :meth:`append` from your own timer or reader thread's signal.
    """

    def __init__(
        self,
        buffer_size: int = 200,
        title_width: int = 120,  # a floor; the boxes grow to fit their titles
        background=DEFAULT_BACKGROUND,
        y_axis_width: int = Y_AXIS_WIDTH,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.buffer_size = buffer_size
        self.title_width = title_width
        self.y_axis_width = y_axis_width
        self._time_window = None  # see set_time_window
        self.channels: dict[str, Channel] = {}
        self.rows: list[PlotRow] = []

        self.time = np.arange(buffer_size, dtype=float)

        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.setBackground(background)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._graphics)

    def add_channel(
        self,
        name: str,
        color="w",
        width: int = 2,
        title: str | None = None,
        subtitle: str = "",
        fill: tuple | None = None,
        fill_labels: tuple[str, str] | None = None,
        center_zero: bool = False,
        plot_with: str | None = None,
        label: str | None = None,
    ) -> Channel:
        """Add a channel and return it.

        By default the channel gets a new plot row. Pass `plot_with` naming an
        existing channel to overlay this one on that channel's plot instead,
        sharing its y-axis; a legend then appears to tell the lines apart, and
         `title` and `subtitle` are ignored because the row already has them.

        `subtitle` is a caption under the row's title; it wraps onto a second
        line if it needs one, and is cut short beyond that.

        `fill` is a (above, below) colour pair that shades the area between
        the trace and zero, and `fill_labels` captions those two regions.
        `center_zero` keeps the y-axis symmetric so zero stays at the middle
        of the plot rather than wherever autoscaling puts it; on a shared row
        it applies to the whole row.

        `label` is what the legend calls this channel, for when `name` is a
        key meant for :meth:`append` rather than something worth reading.
        """
        if name in self.channels:
            raise ValueError(f"channel {name!r} already exists")

        if plot_with is not None:
            if plot_with not in self.channels:
                raise KeyError(f"no such channel to plot with: {plot_with!r}")
            row = self.channels[plot_with].row
        else:
            row = self._add_row(name if title is None else title, subtitle)

        channel = Channel(
            row, name, self.buffer_size, color, width, fill, fill_labels, label
        )
        row.add(channel)
        row.center_zero = row.center_zero or center_zero

        self.channels[name] = channel
        channel.redraw(self.time)
        row.rescale()
        self._apply_time_window()
        return channel

    def _add_row(self, title: str, subtitle: str = "") -> PlotRow:
        index = len(self.rows)
        title_box = TitleBox(title, subtitle, width=self.title_width)
        self._graphics.addItem(title_box, row=index, col=0)

        plot = self._graphics.addPlot(row=index, col=1)
        plot.showGrid(x=True, y=True, alpha=0.2)

        # Pin the left axis width so every row's plot area begins at the same
        # x. Left to itself each axis reserves only as much room as its own
        # widest tick label needs, so rows fall out of line with each other
        # and shift as the data rescales. Labels wider than this are clipped
        # rather than allowed to push the plot over.
        y_axis = plot.getAxis("left")
        y_axis.setWidth(self.y_axis_width)
        y_axis.setStyle(autoExpandTextSpace=False)

        # Scale y to the samples the time window is showing rather than to
        # everything the buffer still holds, so a spike that has scrolled off
        # the left stops flattening the trace that is on screen.
        view_box = plot.getViewBox()
        view_box.enableAutoRange(axis="y")
        view_box.setAutoVisible(y=True)

        if self.rows:
            # Share the time axis with the first row so panning and zooming
            # move every plot together. Every row is time, so only the bottom
            # one spells out the tick values.
            plot.setXLink(self.rows[0].plot)
            self.rows[-1].plot.getAxis("bottom").setStyle(showValues=False)

        row = PlotRow(plot, title_box)
        self.rows.append(row)
        self._fit_titles()
        return row

    def _fit_titles(self) -> None:
        """Widen every title box to hold the longest title on one line.

        The boxes share a layout column, so they all take the same width;
        sizing them to the widest title keeps each one readable in full
        without leaving the shorter rows a ragged edge.
        """
        width = max(
            [self.title_width] + [row.title_box.textWidth() for row in self.rows]
        )
        for row in self.rows:
            row.title_box.setBoxWidth(width)

    def append(self, values: Mapping[str, float], t: float | None = None) -> None:
        """Advance time by one sample and plot `values` ({name: sample}).

        Channels missing from `values` repeat their last sample, so partial
        updates do not punch holes in the trace. Pass `t` to supply a real
        timestamp instead of a sample count.
        """
        self.extend([(t, values)])

    def extend(self, samples) -> None:
        """Append many samples at once, then redraw once.

        `samples` is an iterable of (t, {name: sample}) in time order, with
        the same meaning as :meth:`append`'s arguments. A source faster than
        the frame rate belongs here: the arrays are shifted and the curves
        redrawn a block at a time instead of a sample at a time.
        """
        samples = [(t, values) for t, values in samples]
        if not samples:
            return

        unknown = set().union(*(set(v) for _, v in samples)) - set(self.channels)
        if unknown:
            raise KeyError(f"no such channel(s): {sorted(unknown)}")

        stamps = np.empty(len(samples))
        previous = self.time[-1]
        for i, (t, _) in enumerate(samples):
            stamps[i] = previous = previous + 1 if t is None else t
        keep = min(len(stamps), len(self.time))
        self.time = np.concatenate((self.time[keep:], stamps[-keep:]))

        for name, channel in self.channels.items():
            # Hold the last sample across the updates a channel is absent
            # from, so a channel that reports less often than its neighbours
            # keeps a continuous trace instead of a gap.
            column = np.empty(len(samples))
            held = channel.values[-1]
            for i, (_, values) in enumerate(samples):
                column[i] = held = values.get(name, held)
            channel.extend(column)

        self.redraw()

    def redraw(self) -> None:
        """Push every channel's buffer to its curve and rescale the rows."""
        for channel in self.channels.values():
            channel.redraw(self.time)
        for row in self.rows:
            row.rescale()
        self._apply_time_window()

    def set_time_window(self, span: float | None | bool) -> None:
        """Choose what stretch of time the x-axis shows.

        A number pins the view to the newest `span` of the time axis, in
        whatever unit :meth:`append` is given, or to the whole buffer while
        that holds less than `span`. `None`, the default, always fits the
        view to the buffer, which needs no guess at the sample rate. `False`
        hands the x-axis back to pyqtgraph's autoranging, and the mouse.

        Pinning matters on a live graph: left to autorange, the view takes in
        whatever the buffer still holds, so one bad timestamp — or the seed
        value a part-filled buffer is padded with — stretches the axis and
        squeezes the real trace into a corner of it.
        """
        self._time_window = span
        if span is False:
            for row in self.rows:
                row.plot.enableAutoRange(axis="x")
        else:
            self._apply_time_window()

    def _apply_time_window(self) -> None:
        if self._time_window is False or not self.rows:
            return
        end = float(self.time[-1])
        # Never ask for more history than the buffer holds: a window wider
        # than the samples in hand would leave the trace stranded against the
        # right-hand edge with dead space beside it.
        start = max(
            float(self.time[0]),
            -np.inf if self._time_window is None else end - float(self._time_window),
        )
        if not end > start:
            return  # a flat buffer has no span to show yet
        # The rows are x-linked, so ranging the first ranges all of them.
        self.rows[0].plot.setXRange(start, end, padding=0)

    def reset_time(self, t: float) -> None:
        """Flatten the time buffer to `t`, discarding the back-filled axis.

        A graph constructed before its first real timestamp counts samples
        from zero; calling this with the first stamp that arrives stops that
        placeholder axis from stretching the x-range.
        """
        self.time = np.full(self.buffer_size, float(t))
        self.redraw()

    def clear(self) -> None:
        """Reset every channel's buffer to zero."""
        for channel in self.channels.values():
            channel.clear()
            channel.redraw(self.time)
        for row in self.rows:
            row.rescale()
