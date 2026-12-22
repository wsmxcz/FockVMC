(() => {
  const figures = document.querySelectorAll("figure.benchmark")
  if (!figures.length) return

  const library = document.createElement("script")
  library.src = new URL("plotly/plotly-basic-3.0.1.min.js", document.currentScript.src)
  library.onload = () => figures.forEach(figure => enhance(figure).catch(console.error))
  document.head.append(library)

  function average(values, size) {
    let sum = 0
    const means = []
    values.forEach((value, i) => {
      sum += value
      if (i >= size) sum -= values[i - size]
      if (i >= size - 1) means.push(sum / size)
    })
    return means
  }

  function tick(value) {
    if (value > 0 && value < 0.001) return "10<sup>−" + -Math.log10(value) + "</sup>"
    return String(value).replace("-", "−")
  }

  async function enhance(figure) {
    const images = [...figure.querySelectorAll("img")]
    const response = await fetch(images[0].src.replace(/\.svg$/, ".json"))
    const {charts, spin, window: size} = await response.json()
    const caption = figure.querySelector("figcaption")
    const labels = [...caption.children].map(item => ({
      name: item.textContent,
      color: getComputedStyle(item).getPropertyValue("--series").trim(),
      reference: item.classList.contains("reference")
    }))

    const plot = document.createElement("div")
    plot.setAttribute("aria-label", images.map(img => img.alt).join(" "))
    const layout = {
      width: figure.clientWidth, height: 540,
      margin: {l: 48, r: 20, t: 36, b: 48},
      font: {family: getComputedStyle(figure).fontFamily, size: 13, color: "#506278"},
      showlegend: false, hovermode: "x unified", hoversubplots: "axis",
      xaxis: {
        anchor: "y2", title: {text: spin ? "Total spin <i>S</i>" : "Update"},
        range: spin ? [-0.3, 5.3] : [0, 1000],
        nticks: 6, dtick: spin ? 1 : undefined, showgrid: false, zeroline: false,
        spikethickness: 1
      },
      annotations: []
    }

    const raw = [], lines = []
    charts.forEach(({title, unit, limits, ticks, scale, series}, panel) => {
      // Transform only the plotted coordinates. Averages and hover values retain physical units.
      const axis = scale === "log" ? Math.log10 : scale ? v => Math.asinh(v / scale) : v => v
      const domain = panel ? [0, 0.43] : [0.57, 1]
      layout[panel ? "yaxis2" : "yaxis"] = {
        domain, range: limits.map(axis), tickvals: ticks.map(axis),
        ticktext: ticks.map(tick), ticklabelstandoff: 5,
        gridcolor: "#e6ebf1", zeroline: scale !== "log", zerolinecolor: "#adbaca"
      }
      layout.annotations.push({
        xref: "paper", yref: "paper", x: 0, y: domain[1], xanchor: "left", yanchor: "bottom",
        showarrow: false, yshift: 8, font: {size: 15, color: "#20354c"},
        text: "<b>" + title + "</b>" + (unit ? "  (" + unit + ")" : "")
      })

      series.forEach(({values, errors}, i) => {
        const {name, color, reference} = labels[i]
        const trace = {
          name, yaxis: panel ? "y2" : "y",
          mode: spin ? "lines+markers" : "lines",
          line: {color, width: 2, dash: reference ? "dash" : "solid"},
          y: values.map(axis), customdata: values,
          hovertemplate: name + " · " + title + "<br>%{customdata:.4~g}" +
            (errors ? " ± %{error_y.array:.2g}" : "") + " " + unit + "<extra></extra>"
        }
        if (size) {
          raw.push({...trace, opacity: 0.16, line: {color, width: 1}, hoverinfo: "skip", hovertemplate: null})
          const means = average(values, size)
          trace.x0 = (size - 1) / 2
          trace.customdata = means
          trace.y = means.map(axis)
        }
        if (spin) {
          if (series.length === 1) trace.mode = "markers"
          trace.marker = {size: reference ? 11 : 7, symbol: reference ? "square-open" : "circle"}
          if (errors) trace.error_y = {type: "data", array: errors, color, thickness: 1.5}
        }
        lines.push(trace)
      })
    })

    const traces = raw.concat(lines)
    await Plotly.newPlot(plot, traces, layout, {displayModeBar: false, doubleClick: "reset"})
    figure.replaceChildren(caption, plot)
    const buttons = [...caption.children].map((item, i) => {
      const button = document.createElement("button")
      button.type = "button"
      button.className = item.className
      button.style.setProperty("--series", labels[i].color)
      button.setAttribute("aria-pressed", "true")
      button.onclick = () => {
        const active = button.getAttribute("aria-pressed") === "true"
        if (active && buttons.filter(pressed).length === 1) return
        button.setAttribute("aria-pressed", !active)
        refresh()
      }
      button.append(...item.childNodes)
      item.replaceWith(button)
      return button
    })
    const toggle = document.createElement("input")
    if (size) {
      toggle.type = "checkbox"
      toggle.checked = true
      toggle.onchange = refresh
      const label = document.createElement("label")
      label.append(toggle, "Raw data")
      label.title = "Lines show the centered " + size + "-update mean"
      caption.append(label)
    }
    function pressed(button) {
      return button.getAttribute("aria-pressed") === "true"
    }

    function refresh() {
      const active = labels.filter((_, i) => pressed(buttons[i]))
      const visible = traces.map((trace, i) =>
        (i >= raw.length || toggle.checked) && active.some(label => label.name === trace.name))
      Plotly.restyle(plot, {visible})
    }
    new ResizeObserver(() => {
      if (layout.width !== figure.clientWidth) Plotly.relayout(plot, {width: figure.clientWidth})
    }).observe(figure)
  }
})()
