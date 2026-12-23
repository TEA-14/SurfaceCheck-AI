import { examplesByIndex } from "./samples";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  ScanLine,
  ScanSearch,
  ChartColumn,
  ArrowUpRight,
  ImagePlus,
  Upload,
  RotateCcw,
  Scan,
  CircleAlert,
  Activity,
  TriangleAlert,
  Clock3,
  Cpu,
  LoaderCircle,
  Check,
  Images,
  Maximize2,
  X,
} from "lucide-react";
import {
  api,
  Info,
  Metrics,
  Prediction,
  docs,
  github,
  predict,
  percent,
} from "./api";
import { Evaluation } from "./Evaluation";
import "./style.css";

const names = ["Fracture", "Smooth", "Texture", "Fine line"];
const sample = (i: number) => "/samples/" + i + ".jpg";

function Result({
  result: r,
  busy,
  info,
  index,
}: {
  index: number;
  result?: Prediction;
  busy: boolean;
  info?: Info;
}) {
  const positive = r?.predicted_class === "Crack";
  return (
    <article className="result" aria-live="polite">
      <h2>
        <Activity />
        Prediction results
      </h2>
      <div className="pad">
        {r ? (
          <>
            <div className={"verdict " + (positive ? "warning" : "")}>
              {positive ? <TriangleAlert /> : <Scan />}
              <div>
                <small>Model prediction</small>
                <h3>
                  {positive
                    ? "Potential Crack Detected"
                    : "No Crack Detected by Model"}
                </h3>
              </div>
            </div>
            <>
              {index >= 0 && (
                <p
                  className={
                    "truth " +
                    (positive !== examplesByIndex[index].hasCrack
                      ? "incorrect"
                      : "")
                  }
                >
                  Dataset label ·{" "}
                  {examplesByIndex[index].hasCrack ? "Crack" : "No crack"}{" "}
                  {positive !== examplesByIndex[index].hasCrack
                    ? " · " + (positive ? "False positive" : "False negative")
                    : " · Correct prediction"}
                </p>
              )}
            </>
            <small>Class probabilities</small>
            {(
              [
                ["Crack", r.crack_probability],
                ["No crack", r.non_crack_probability],
              ] as const
            ).map(([label, p]) => (
              <div className="prob" key={label}>
                <div className="flex justify-between">
                  <span>{label}</span>
                  <b>{percent(p)}</b>
                </div>
                <div className="track">
                  <div style={{ width: percent(p) }} />
                </div>
              </div>
            ))}
          </>
        ) : (
          <div className="waiting">
            {busy ? <LoaderCircle className="animate-spin" /> : <ScanSearch />}
            <h3>{busy ? "Analyzing image…" : "Ready for inspection"}</h3>
            <p>
              {busy
                ? info
                  ? "Extracting edges and estimating probabilities."
                  : "Starting the model. The first request after inactivity can take up to a minute."
                : "Choose an image and select Analyze image."}
            </p>
          </div>
        )}
        <dl>
          <dt>
            <Clock3 />
            Inference time
          </dt>
          <dd>{r ? r.inference_ms.toFixed(2) + " ms" : "—"}</dd>
          <dt>
            <Cpu />
            Model
          </dt>
          <dd>
            {info?.name ?? "—"} {info && "· v" + info.version}
          </dd>
        </dl>
        <div className="notice">
          <CircleAlert />
          <p>
            Probabilities are model estimates. Shadows and joints can resemble
            cracks, and thin cracks may be missed. This tool cannot assess
            structural safety.
          </p>
        </div>
      </div>
    </article>
  );
}

function App() {
  const [evaluation, setEvaluation] = useState(false);
  const [info, setInfo] = useState<Info>();
  const [metrics, setMetrics] = useState<Metrics>();
  const [error, setError] = useState("");
  const [offline, setOffline] = useState(false);
  const [source, setSource] = useState<File | string | null>(sample(0));
  const [preview, setPreview] = useState(sample(0));
  const [result, setResult] = useState<Prediction>();
  const [busy, setBusy] = useState(false);
  const [drag, setDrag] = useState(false);
  const request = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const modal = useRef<HTMLDialogElement>(null);

  async function run(image: File | string) {
    request.current?.abort();
    const task = new AbortController();
    request.current = task;
    setResult(undefined);
    setBusy(true);
    setError("");
    try {
      const data = await predict(image, task.signal);
      if (!task.signal.aborted) setResult(data);
    } catch (e) {
      if (!task.signal.aborted)
        setError(e instanceof Error ? e.message : "Analysis failed.");
    } finally {
      if (!task.signal.aborted) setBusy(false);
    }
  }
  function choose(image: File | string | null) {
    request.current?.abort();
    setBusy(false);
    setError("");
    setResult(undefined);
    setSource(image);
    if (typeof image === "string") void run(image);
  }
  function upload(files: FileList | null) {
    if (!files?.length) return;
    const file = files[0];
    choose(null);
    if (files.length !== 1) return setError("Select a single image.");
    if (!["image/jpeg", "image/png"].includes(file.type))
      return setError("Please select a JPEG or PNG.");
    if (file.size > 5 * 1024 * 1024) return setError("Image exceeds 5 MB.");
    choose(file);
  }
  useEffect(() => {
    const url =
      source instanceof File ? URL.createObjectURL(source) : source || "";
    setPreview(url);
    return () => {
      if (source instanceof File) URL.revokeObjectURL(url);
    };
  }, [source]);
  useEffect(() => {
    Promise.all([api<Info>("/model-info"), api<Metrics>("/metrics")])
      .then(([i, m]) => {
        setInfo(i);
        setMetrics(m);
      })
      .catch(() => setOffline(true));
    void run(sample(0));
    return () => request.current?.abort();
  }, []);
  const open = (i: number) => {
    choose(sample(i));
    setEvaluation(false);
  };
  return (
    <>
      <header>
        <div className="wrap top">
          <div className="brand">
            <ScanLine />
            SurfaceCheck <span>AI</span>
          </div>
          <nav>
            {["Inspection", "Model evaluation"].map((name, i) => (
              <button
                key={name}
                className={evaluation === !!i ? "active" : ""}
                onClick={() => setEvaluation(!!i)}
              >
                {i ? <ChartColumn /> : <ScanSearch />}
                {name}
              </button>
            ))}
          </nav>
          <div className="links">
            {github && <a href={github}>GitHub</a>}
            <a href={docs} target="_blank" rel="noreferrer">
              API docs <ArrowUpRight />
            </a>
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="heading">
          <div>
            <h1>{evaluation ? "Model evaluation" : "Surface inspection"}</h1>
            <p>
              {evaluation
                ? "Performance on 600 held-out concrete patches."
                : "Analyze a close-up of concrete for visible signs of cracking."}
            </p>
          </div>
          <div className={"status " + (offline ? "down" : "")}>
            <i />
            {offline ? "API unavailable" : info ? "Model online" : "Connecting"}
          </div>
        </div>
        {offline && (
          <div role="alert">
            API unavailable.{" "}
            <button onClick={() => location.reload()}>Retry</button>
          </div>
        )}
        {evaluation ? (
          info &&
          metrics && <Evaluation info={info} m={metrics} select={open} />
        ) : (
          <div className="columns">
            <article className="workspace">
              <h2>
                <Images />
                Inspection image
                <button className="reset" onClick={() => choose(null)}>
                  <RotateCcw />
                  Reset
                </button>
              </h2>
              <div className="pad">
                <input
                  type="file"
                  accept="image/jpeg,image/png"
                  hidden
                  ref={input}
                  onChange={(e) => {
                    upload(e.target.files);
                    e.target.value = "";
                  }}
                />
                <div
                  className={"stage " + (drag ? "drag" : "")}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDrag(true);
                  }}
                  onDragLeave={() => setDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDrag(false);
                    upload(e.dataTransfer.files);
                  }}
                >
                  {preview ? (
                    <>
                      <img
                        src={preview}
                        alt="Concrete surface preview"
                        onError={() => {
                          choose(null);
                          setError("Image could not be opened.");
                        }}
                      />
                      <span className="filename">
                        {source instanceof File
                          ? source.name
                          : "Sample 0" +
                            (names.findIndex((_, i) => sample(i) === source) +
                              1)}
                      </span>
                      <button
                        className="zoom"
                        aria-label="Enlarge image"
                        onClick={() => modal.current?.showModal()}
                      >
                        <Maximize2 />
                      </button>
                    </>
                  ) : (
                    <button
                      className="empty"
                      onClick={() => input.current?.click()}
                    >
                      <ImagePlus />
                      Drop an image here or browse
                    </button>
                  )}
                </div>
                <div className="caption">
                  Drag and drop or upload · JPEG, PNG up to 5 MB
                </div>
                <small>Sample images</small>
                <div className="samples">
                  {names.map((name, i) => (
                    <button
                      key={name}
                      aria-pressed={sample(i) === source}
                      onClick={() => open(i)}
                    >
                      <img src={sample(i)} alt="" />
                      <span>{name}</span>
                      {sample(i) === source && <Check />}
                    </button>
                  ))}
                </div>
                {error && <div role="alert">{error}</div>}
                <div className="actions">
                  <button onClick={() => input.current?.click()}>
                    <Upload />
                    Upload image
                  </button>
                  <button
                    disabled={!source || busy}
                    onClick={() => source && run(source)}
                  >
                    {busy ? (
                      <LoaderCircle className="animate-spin" />
                    ) : (
                      <ScanSearch />
                    )}
                    {busy ? "Analyzing…" : "Analyze image"}
                  </button>
                </div>
              </div>
            </article>
            <Result
              index={names.findIndex((_, i) => sample(i) === source)}
              result={result}
              busy={busy}
              info={info}
            />
          </div>
        )}
        <footer>
          <span>SurfaceCheck AI · Educational prototype</span>
          <a href="https://doi.org/10.17632/5y9wdsg2zt.2">
            Images © Çağlar Fırat Özgenel · Mendeley Data v2
          </a>{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>
        </footer>
        <dialog ref={modal}>
          <button
            aria-label="Close image"
            onClick={() => modal.current?.close()}
          >
            <X />
          </button>
          {preview && <img src={preview} alt="Enlarged concrete patch" />}
        </dialog>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
