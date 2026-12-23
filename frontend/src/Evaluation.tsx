import { Info, Metrics, percent } from "./api";
import { ChartNoAxesCombined, Grid2x2, BookOpen } from "lucide-react";
export function Evaluation({
  info,
  m,
  select,
}: {
  info: Info;
  m: Metrics;
  select: (i: number) => void;
}) {
  const [[tn, fp], [fn, tp]] = m.confusion_matrix;
  return (
    <>
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-5">
        {(["accuracy", "precision", "recall", "f1"] as const).map((k) => (
          <article key={k} className="metric">
            <small>{k === "f1" ? "F1 score" : k}</small>
            <strong>{(m[k] * 100).toFixed(2)}%</strong>
          </article>
        ))}
      </div>
      <div className="columns">
        <article>
          <h2>
            <Grid2x2 />
            Confusion matrix
          </h2>
          <div className="pad">
            <p>Rows show the actual label. Columns show the prediction.</p>
            <table>
              <thead>
                <tr>
                  <th>Actual ↓</th>
                  <th>No crack</th>
                  <th>Crack</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th>No crack</th>
                  <td>{tn}</td>
                  <td className="miss">{fp}</td>
                </tr>
                <tr>
                  <th>Crack</th>
                  <td className="miss">{fn}</td>
                  <td>{tp}</td>
                </tr>
              </tbody>
            </table>
            <p>
              {fp} intact patches were flagged. The model missed {fn} labeled
              cracks. Select an example to inspect the prediction.
            </p>
            <div className="grid grid-cols-2 gap-2 mt-4">
              {[
                "True positive",
                "True negative",
                "False positive",
                "False negative",
              ].map((name, i) => (
                <button className="case" key={name} onClick={() => select(i)}>
                  <img src={"/samples/" + i + ".jpg"} />
                  {name}
                </button>
              ))}
            </div>
          </div>
        </article>
        <article>
          <h2>
            <ChartNoAxesCombined />
            Evaluation protocol
          </h2>
          <div className="pad">
            <a
              className="link"
              href={info.source}
              target="_blank"
              rel="noreferrer"
            >
              {info.dataset} ↗
            </a>
            <p className="my-3">
              4,000 balanced patches · {info.training_samples.toLocaleString()}{" "}
              train / 600 validation / {m.test_samples} test. Similar patches
              were grouped before splitting.
            </p>
            <p>
              Grayscale → 96 × 96 → {info.feature_count.toLocaleString()} HOG
              features → training-set scaling → logistic regression.
            </p>
            <dl>
              <dt>ROC-AUC</dt>
              <dd>{m.roc_auc.toFixed(4)}</dd>
              <dt>Decision threshold</dt>
              <dd>{percent(0.5)}</dd>
              <dt>Median / p95 inference</dt>
              <dd>
                {m.median_ms} / {m.p95_ms} ms
              </dd>
            </dl>
            <small className="flex items-center gap-2 mb-2">
              <BookOpen size={15} />
              Limitations
            </small>
            {info.limitations.map((l) => (
              <p key={l} className="mb-1">
                {l}
              </p>
            ))}
          </div>
        </article>
      </div>
    </>
  );
}
