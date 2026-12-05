import { fmtAcres, fmtDate } from "../lib/geo.js";
import TrendChart from "./TrendChart.jsx";
import SignalChart from "./SignalChart.jsx";
import { farmSentence, zoneSentence } from "../lib/plain.js";
import { riskLabel, riskSolid, riskText } from "../lib/risk.js";

export default function Sidebar({ meta, fields, risk, prevRisk, history, index, onIndex, selected, hovered, onSelect, onZone, zoneCfg, setZoneCfg, zoneList, layers, setLayers }) {
  const stats = Object.fromEntries((risk?.fields ?? []).map((f) => [f.name, f]));
  const sorted = [...fields].sort((a, b) => (stats[b.properties.name]?.peak_risk ?? 0) - (stats[a.properties.name]?.peak_risk ?? 0));
  const active = fields.find((f) => f.properties.name === selected);
  const activeStats = active ? stats[active.properties.name] : null;
  const s = risk?.summary;

  return (
    <aside className="sidebar" aria-label="Farm overview">
      {risk && (
        <section className="panel risk-panel">
          <h3>{risk.title ?? "Predicted outbreak risk"}</h3>
          <p className="muted small">{risk.explain ?? `Chance that fungal blight shows up in the next ${risk.horizon_days} days, from the scan of ${fmtDate(risk.date)}.`}</p>
          <p className="plain" aria-live="polite">{farmSentence({ risk, meta, zones: zoneList, prev: prevRisk })}</p>
          {prevRisk && (() => {
            const d = s.acres_high - prevRisk.summary.acres_high;
            return <p className={"delta " + (d > 0.05 ? "up" : d < -0.05 ? "down" : "")}>{d > 0.05 ? "▲" : d < -0.05 ? "▼" : "•"} {d >= 0 ? "+" : "−"}{fmtAcres(Math.abs(d))} high-risk acres since {fmtDate(prevRisk.date)}</p>;
          })()}
          <dl className="stats">
            <div><dt>{risk.kind === "stress_index" ? "High-stress area, acres" : "High-risk area, acres"}</dt><dd className="num bad">{fmtAcres(s.acres_high)}</dd></div>
            <div><dt>Share of farm</dt><dd className="num">{((s.acres_high / meta.farm_acres) * 100).toFixed(1)}<span>%</span></dd></div>
            <div><dt>Peak risk</dt><dd className="num" style={{ color: riskText(s.peak_risk) }}>{s.peak_risk.toFixed(2)}</dd></div>
            <div><dt>Moderate, acres</dt><dd className="num">{fmtAcres(s.acres_moderate)}</dd></div>
          </dl>
          <h4>Priority zones</h4>
          <label className="slider flush">
            <span>Risk at least <b className="num">{zoneCfg.threshold.toFixed(2)}</b></span>
            <input type="range" min="30" max="90" step="5" value={Math.round(zoneCfg.threshold * 100)} aria-label="Risk threshold"
              onChange={(e) => setZoneCfg({ ...zoneCfg, threshold: e.target.value / 100 })} />
          </label>
          <label className="slider flush">
            <span>Area at least <b className="num">{zoneCfg.minAcres}</b> ac</span>
            <input type="range" min="0" max="20" step="1" value={zoneCfg.minAcres} aria-label="Smallest zone area in acres"
              onChange={(e) => setZoneCfg({ ...zoneCfg, minAcres: Number(e.target.value) })} />
          </label>
          <label className="toggle"><input type="checkbox" checked={zoneCfg.outline} onChange={(e) => setZoneCfg({ ...zoneCfg, outline: e.target.checked })} /><span>Outline zones on the map</span></label>
          {zoneList.length === 0 && <p className="muted small">No area of {zoneCfg.minAcres} acres or more reaches risk {zoneCfg.threshold.toFixed(2)}. Lower either slider to see smaller zones.</p>}
          <ul className="zones">
            {zoneList.map((z, i) => (
              <li key={z.id}>
                <button type="button" className="zone-row" onClick={() => onZone(z)}>
                  <span className="zone-id" style={{ background: riskSolid(z.peak) }}>{z.id}</span>
                  <span className="fname">{z.field ?? "Outside field boundaries"}<small>{z.crop ? `${z.crop}, ` : ""}peak {z.peak.toFixed(2)}</small></span>
                  <span className="num">{fmtAcres(z.acres)} ac</span>
                </button>
                {risk.kind !== "stress_index" && <p className="zone-plain">{zoneSentence(z, risk.horizon_days, i)}</p>}
              </li>
            ))}
          </ul>
          {zoneList.length > 0 && <p className="muted small">{zoneList.length} zone{zoneList.length > 1 ? "s" : ""}, {fmtAcres(zoneList.reduce((s, z) => s + z.acres, 0))} acres in total.</p>}
        </section>
      )}

      <section className="panel">
        <h2>{meta.name}</h2>
        <p className="muted small">{meta.description ?? `Hyperspectral scan of a 1,000-acre farm: ${meta.bands} bands, ${meta.pixel_size_m} m pixels. All imagery on this page is simulated.`}</p>
      </section>

      <section className="panel">
        <h3>Layers</h3>
        <label className="toggle"><input type="checkbox" checked={layers.risk} onChange={(e) => setLayers({ ...layers, risk: e.target.checked })} /><span>{risk.kind === "stress_index" ? "Stress index heatmap" : "Disease risk heatmap"}</span></label>
        <label className="slider" style={{ opacity: layers.risk ? 1 : 0.45 }}>
          <span>Heatmap opacity</span>
          <input type="range" min="20" max="100" value={Math.round(layers.riskOpacity * 100)} disabled={!layers.risk} onChange={(e) => setLayers({ ...layers, riskOpacity: e.target.value / 100 })} aria-label="Heatmap opacity" />
        </label>
        <label className="toggle"><input type="checkbox" checked={layers.imagery} onChange={(e) => setLayers({ ...layers, imagery: e.target.checked })} /><span>Satellite imagery</span></label>
        <label className="slider" style={{ opacity: layers.imagery ? 1 : 0.45 }}>
          <span>Imagery opacity</span>
          <input type="range" min="20" max="100" value={Math.round(layers.opacity * 100)} disabled={!layers.imagery} onChange={(e) => setLayers({ ...layers, opacity: e.target.value / 100 })} aria-label="Imagery opacity" />
        </label>
        <label className="toggle"><input type="checkbox" checked={layers.boundaries} onChange={(e) => setLayers({ ...layers, boundaries: e.target.checked })} /><span>Field boundaries</span></label>
        <label className="toggle"><input type="checkbox" checked={layers.labels} onChange={(e) => setLayers({ ...layers, labels: e.target.checked })} /><span>Field labels</span></label>
      </section>

      {fields.length > 0 && <section className="panel">
        <h3>Fields, highest risk first</h3>
        <ul className="fields" role="listbox" aria-label="Fields">
          {sorted.map((f) => {
            const p = f.properties, st = stats[p.name];
            return (
              <li key={p.name}>
                <button type="button" role="option" aria-selected={selected === p.name}
                  className={"field-row" + (selected === p.name ? " selected" : "") + (hovered === p.name ? " hover" : "")}
                  onClick={() => onSelect(selected === p.name ? null : p.name)}>
                  <i style={{ background: meta.crops?.[p.crop] ?? "#56655c" }} />
                  <span className="fname">{p.name}<small>{p.crop}, {fmtAcres(p.acres)} ac</small></span>
                  {st && <span className="risk-chip num" style={{ background: riskSolid(st.peak_risk) }} title={`Peak risk ${st.peak_risk.toFixed(2)}`}>{st.peak_risk.toFixed(2)}</span>}
                </button>
              </li>
            );
          })}
        </ul>
        {active && activeStats && (
          <div className="detail">
            <b>{active.properties.name}, {active.properties.crop}</b>
            <span>{fmtAcres(active.properties.acres)} acres</span>
            <span>Peak risk <b className="num">{activeStats.peak_risk.toFixed(2)}</b> ({riskLabel(activeStats.peak_risk)}), average <b className="num">{activeStats.mean_risk.toFixed(2)}</b></span>
            <span>{fmtAcres(activeStats.acres_high)} acres at high risk, {fmtAcres(activeStats.acres_moderate)} at moderate risk</span>
          </div>
        )}
      </section>}

      {history.dates.length > 1 && (
        <section className="panel">
          <h3>Area at risk over time</h3>
          <TrendChart history={history.history} index={index} onIndex={onIndex} />
        </section>
      )}

      {history.signals && history.dates.length > 1 && (
        <section className="panel">
          <h3>Spectral signals</h3>
          <SignalChart signals={history.signals} dates={history.dates} index={index} />
        </section>
      )}

      <section className="panel">
        <h3>Scan dates</h3>
        <ul className="dates">
          {history.dates.map((d, i) => (
            <li key={d}><button type="button" className={"num" + (i === index ? " current" : "")} onClick={() => onIndex(i)}>{fmtDate(d)}</button></li>
          ))}
        </ul>
        <p className="muted small">One simulated scan per week. Use the timeline under the map to play through them.</p>
      </section>
    </aside>
  );
}
