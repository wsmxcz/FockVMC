(() => {
  const figures = document.querySelectorAll("figure.benchmark")
  if (!figures.length) return

  const library = document.createElement("script")
  library.src = new URL("plotly/plotly-basic-3.0.1.min.js", document.currentScript.src)
  library.onload = () => figures.forEach(figure => enhance(figure).catch(console.error))
  document.head.append(library)

  function element(tag, className = "", text = "") {
    const node = document.createElement(tag)
    node.className = className
    node.textContent = text
    return node
  }

  function unitLabel(unit) {
    const label = element("small")
    if (unit.startsWith("J₁")) {
      label.append(element("var", "", "J"), element("sub", "", "1"))
    } else if (unit.startsWith("t")) {
      label.append(element("var", "", "t"))
    } else if (unit === "10⁻³ Ha²") {
      label.append("10", element("sup", "", "−3"), " Ha")
    } else {
      label.textContent = unit
    }
    if (unit.endsWith("²")) label.append(element("sup", "", "2"))
    return label
  }

  function tick(v) {
    if (!v || (Math.abs(v) >= .01 && Math.abs(v) < 1000)) return String(v).replace("-", "−")
    const sign = v < 0 ? "−" : ""
    const exponent = Math.round(Math.log10(Math.abs(v)))
    return sign + "10<sup>" + String(exponent).replace("-", "−") + "</sup>"
  }

  function average(values, windowSize) {
    let sum = 0
    const result = []
    for (let i = 0; i < values.length; i++) {
      sum += values[i]
      if (i >= windowSize) sum -= values[i - windowSize]
      if (i >= windowSize - 1) result.push(sum / windowSize)
    }
    return result
  }

  // Keep the original units for averaging and inspecting individual updates.
  function traces(chart, labels, windowSize, axis) {
    const raw = [], curves = []
    chart.series.forEach(({values, errors}, i) => {
      const {name, color, reference} = labels[i]
      const line = {color, width: 2.15, simplify: false}
      const trace = {
        type: "scatter", mode: "lines", name, line, x0: 0, dx: 1,
        y: values.map(axis), customdata: values, hoverinfo: "none"
      }
      if (windowSize) {
        raw.push({...trace, meta: "raw", opacity: labels.length === 3 ? .17 : .24,
          line: {...line, width: 1}})
        const means = average(values, windowSize)
        curves.push({...trace, x0: (windowSize - 1) / 2, customdata: means,
          y: means.map(axis), hoverinfo: "skip"})
      } else {
        if (reference || errors) {
          trace.mode = chart.series.length === 1 ? "markers" : "lines+markers"
          trace.marker = {color, size: reference ? 12 : 8, symbol: reference ? "square-open" : "circle"}
          if (reference) trace.line.dash = "dash"
          if (errors) trace.error_y = {array: errors, type: "data", color, width: 5, thickness: 1.6}
        }
        curves.push(trace)
      }
    })
    return raw.concat(curves)
  }

  async function draw(chart, img, labels, {window: windowSize, spin, charts}) {
    const last = chart === charts.at(-1)
    const {title, unit, limits, ticks, scale} = chart
    function axis(value) {
      if (scale === "log") return Math.log10(value)
      return scale ? Math.asinh(value / scale) : value
    }
    const metric = element("div", "metric")
    const header = element("header", "", title)
    const output = element("output")
    header.append(unitLabel(unit), output)
    const plot = element("div", "plot")
    plot.setAttribute("aria-label", img.alt)
    metric.append(header, plot)
    const count = chart.series[0].values.length
    const padding = .3
    const range = spin ? [-padding, count - 1 + padding] : [0, count]
    const margin = {l: 52, r: 22, b: last ? 50 : 10, t: 10}
    const layout = {
      width: img.parentElement.clientWidth, height: 183 + margin.t + margin.b, margin,
      font: {family: getComputedStyle(img).fontFamily, size: 13, color: "#53677c"},
      hovermode: "x", hoverdistance: 48, showlegend: false,
      xaxis: {
        range, nticks: 6, dtick: spin ? 1 : undefined, showticklabels: last,
        showgrid: false, zeroline: false, showspikes: false,
        title: last ? {text: spin ? "Total spin <i>S</i>" : "Update", standoff: 8, font: {size: 14}} : undefined
      },
      yaxis: {
        range: limits.map(axis), tickvals: ticks.map(axis), ticktext: ticks.map(v => tick(v) + "  "),
        gridcolor: "#e5ebf0", zeroline: scale !== "log", zerolinecolor: "#a7b8c7"
      }
    }
    await Plotly.newPlot(plot, traces(chart, labels, windowSize, axis), layout,
      {displayModeBar: false, doubleClick: false, scrollZoom: false})
    const cursor = element("div", "cursor")
    cursor.style.insetBlock = `${margin.t}px ${margin.b}px`
    cursor.hidden = true
    plot.append(cursor)
    const initial = {"xaxis.range": [...range], "yaxis.range": limits.map(axis)}
    return {metric, plot, cursor, output, initial}
  }

  function formatValue(value, error) {
    if (!error) return value.toLocaleString("en-US", {maximumSignificantDigits: 5})
    const digits = Math.max(0, 1 - Math.floor(Math.log10(error)))
    return value.toFixed(digits) + " ± " + error.toPrecision(2)
  }

  function showValues({plot, output, cursor}, x) {
    const {margin, width, xaxis} = plot.layout
    const [lo, hi] = xaxis.range
    const fraction = (x - lo) / (hi - lo)
    cursor.style.left = margin.l + fraction * (width - margin.l - margin.r) + "px"
    cursor.hidden = false
    if (xaxis.showticklabels) cursor.replaceChildren(element("span", "", x))

    output.replaceChildren()
    for (const trace of plot.data) {
      if (trace.visible === false || trace.hoverinfo === "skip") continue
      const index = Math.round(x - trace.x0)
      const value = trace.customdata[index]
      if (value == null) continue
      const label = element("span", "", formatValue(value, trace.error_y?.array[index]))
      label.style.color = trace.line.color
      label.title = trace.name
      output.append(label)
    }
  }

  function clearValues(panels) {
    for (const {cursor, output} of panels) {
      cursor.hidden = true
      output.replaceChildren()
    }
  }

  function controls(legend, labels, panels, hasNoise) {
    const visible = new Set(labels.map(label => label.name))
    let noise = hasNoise

    function refresh() {
      clearValues(panels)
      for (const {plot} of panels) {
        Plotly.restyle(plot, {
          visible: plot.data.map(t => plot.data.length === 1 || (visible.has(t.name) && (noise || t.meta !== "raw"))),
          hoverinfo: plot.data.map(t => noise && t.meta !== "raw" ? "skip" : "none")
        })
      }
    }

    function toggle(label, className, change) {
      const button = element("button", className, label)
      button.type = "button"
      button.setAttribute("aria-pressed", true)
      button.onclick = () => {
        button.setAttribute("aria-pressed", change())
        refresh()
      }
      return button
    }
    legend.replaceChildren()
    for (const {name, color, reference, item} of labels) {
      const button = toggle("", reference ? "series reference" : "series", () => {
        if (!visible.has(name)) visible.add(name)
        else if (visible.size > 1) visible.delete(name)
        return visible.has(name)
      })
      button.append(item)
      button.style.setProperty("--series", color)
      legend.append(button)
    }
    const actions = element("div", "actions")
    legend.append(actions)
    const reset = element("button", "reset", "Reset")
    reset.hidden = true
    reset.type = "button"
    actions.append(reset)
    if (hasNoise) actions.append(toggle("Noise", "noise", () => noise = !noise))

    return reset
  }

  function linkPanels(figure, panels, reset) {
    const inspect = ({points}) => panels.forEach(panel => showValues(panel, points[0].x))
    reset.onclick = () => {
      clearValues(panels)
      for (const {plot, initial} of panels) Plotly.relayout(plot, structuredClone(initial))
      reset.hidden = true
    }
    for (const {plot} of panels) {
      plot.on("plotly_hover", inspect)
      plot.on("plotly_click", inspect)
      plot.on("plotly_unhover", () => clearValues(panels))
      plot.on("plotly_doubleclick", reset.onclick)
      plot.on("plotly_relayout", event => {
        if ("xaxis.range[0]" in event) {
          for (const other of panels) {
            if (other.plot !== plot) Plotly.relayout(other.plot, {"xaxis.range": [...plot.layout.xaxis.range]})
          }
        }
        if ("xaxis.range[0]" in event || "yaxis.range[0]" in event) reset.hidden = false
      })
    }
    new ResizeObserver(() => {
      for (const {plot} of panels) {
        if (plot.layout.width !== figure.clientWidth) Plotly.relayout(plot, {width: figure.clientWidth})
      }
    }).observe(figure)
  }

  async function enhance(figure) {
    const images = [...figure.querySelectorAll("img")]
    const response = await fetch(images[0].src.replace(/\.svg$/, ".json"))
    const data = await response.json()
    const legend = figure.querySelector("figcaption")
    const labels = [...legend.children].map(item => ({
      item, name: item.textContent, reference: item.classList.contains("reference"),
      color: getComputedStyle(item).getPropertyValue("--series").trim()
    }))
    const panels = await Promise.all(data.charts.map((chart, i) => draw(chart, images[i], labels, data)))
    panels.forEach(({metric}, i) => images[i].replaceWith(metric))
    const reset = controls(legend, labels, panels, data.window > 0)
    linkPanels(figure, panels, reset)
  }
})()
