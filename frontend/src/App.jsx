import { useState, useEffect } from 'react';

const API_URL = 'http://127.0.0.1:5000/api';

function App() {
  const [estado, setEstado] = useState(null);
  const [grafica, setGrafica] = useState('');
  const [peso, setPeso] = useState('');
  const [distancia, setDistancia] = useState('');
  const [prediccion, setPrediccion] = useState(null);
  const [cargando, setCargando] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/estado`)
      .then((res) => {
        if (!res.ok) throw new Error('No se pudo conectar con el servidor Python.');
        return res.json();
      })
      .then((data) => {
        setEstado(data);
        setGrafica(data.grafica_b64);
      })
      .catch((err) => setError(err.message));
  }, []);

  const handlePredecir = async (e) => {
    e.preventDefault();
    setError(null);
    setCargando(true);

    try {
      const response = await fetch(`${API_URL}/predecir`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          peso: parseFloat(peso),
          distancia: parseFloat(distancia),
        }),
      });

      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Error al predecir.');

      setPrediccion(data);
      setGrafica(data.grafica_b64);
    } catch (err) {
      setError(err.message);
    } finally {
      setCargando(false);
    }
  };

  if (error && !estado) {
    return (
      <div className="container py-5">
        <div className="alert alert-danger">
          <strong>Error de conexión:</strong> {error} (Verifica que <code>python api.py</code> esté ejecutándose).
        </div>
      </div>
    );
  }

  if (!estado) {
    return (
      <div className="d-flex justify-content-center align-items-center vh-100">
        <div className="spinner-border text-primary" role="status"></div>
      </div>
    );
  }

  const { metricas } = estado;
  const lr = metricas.regresion_logistica;
  const svm = metricas.svm;

  return (
    <div className="bg-light min-vh-100 py-4">
      <div className="container" style={{ maxWidth: '1120px' }}>
        
        <div className="mb-4 pb-2 border-bottom d-flex flex-wrap justify-content-between align-items-end">
          <div>
            <h4 className="fw-bold mb-1 text-dark">Clasificación de Prioridad de Envíos</h4>
            <p className="text-muted small mb-0">
              Comparación de Aprendizaje Supervisado Regresión Logística vs. Máquina de Soporte Vectorial (SVM)
            </p>
          </div>
          <span className="badge bg-secondary">Dataset: {metricas.total_registros} registros (80% Train / 20% Test)</span>
        </div>

        <div className="row g-4">
          

          <div className="col-lg-5">
            <div className="card border-0 shadow-sm mb-3">
              <div className="card-body p-4">
                <h6 className="fw-bold mb-3">Ingresar Nuevo Paquete</h6>

                {error && <div className="alert alert-danger py-2 small">{error}</div>}

                <form onSubmit={handlePredecir}>
                  <div className="mb-3">
                    <label className="form-label small fw-semibold">Peso del paquete (kg)</label>
                    <input
                      type="number"
                      step="0.1"
                      min="0.1"
                      max="100"
                      className="form-control"
                      placeholder="Ej: 5.5"
                      value={peso}
                      onChange={(e) => setPeso(e.target.value)}
                      required
                    />
                  </div>

                  <div className="mb-3">
                    <label className="form-label small fw-semibold">Distancia de destino (km)</label>
                    <input
                      type="number"
                      step="1"
                      min="1"
                      max="2000"
                      className="form-control"
                      placeholder="Ej: 320"
                      value={distancia}
                      onChange={(e) => setDistancia(e.target.value)}
                      required
                    />
                  </div>

                  <button type="submit" className="btn btn-dark w-100 fw-semibold" disabled={cargando}>
                    {cargando ? 'Evaluando...' : 'Predecir Prioridad'}
                  </button>
                </form>
              </div>
            </div>

            {prediccion && (
              <div className="card border-0 shadow-sm">
                <div className="card-body p-4">
                  <div className="d-flex justify-content-between align-items-center mb-3">
                    <span className="text-muted small">
                      Entrada: <strong>{prediccion.peso} kg</strong> | <strong>{prediccion.distancia} km</strong>
                    </span>
                    <span className={`badge fs-6 ${prediccion.svm.clase === 1 ? 'bg-danger' : 'bg-primary'}`}>
                      {prediccion.svm.etiqueta}
                    </span>
                  </div>

                  <ul className="list-group list-group-flush small mb-3 border rounded">
                    <li className="list-group-item d-flex justify-content-between">
                      <span><strong>SVM</strong> predice:</span>
                      <span>
                        <strong>{prediccion.svm.etiqueta}</strong> ({prediccion.svm.confianza}% prob.)
                      </span>
                    </li>
                    <li className="list-group-item d-flex justify-content-between">
                      <span><strong>Reg. Logística</strong> predice:</span>
                      <span>
                        <strong>{prediccion.regresion_logistica.etiqueta}</strong> (
                        {prediccion.regresion_logistica.clase === 1
                          ? prediccion.regresion_logistica.prob_express
                          : prediccion.regresion_logistica.prob_normal}% prob.)
                      </span>
                    </li>
                    <li className="list-group-item d-flex justify-content-between bg-light">
                      <span>Tarifa automática calculada:</span>
                      <strong>${prediccion.tarifa_usd.toFixed(2)} USD</strong>
                    </li>
                  </ul>

                  <p className="small text-muted mb-2">
                    <strong>Decisión operativa:</strong> {prediccion.accion_operativa}
                  </p>

                  {prediccion.alerta && (
                    <div className={`alert alert-${prediccion.tipo_alerta} py-2 px-3 mb-0 small`}>
                      {prediccion.alerta}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>

          <div className="col-lg-10">
            <div className="card border-0 shadow-sm h-100">
              <div className="card-body p-3 d-flex flex-column justify-content-between">
                {grafica && (
                  <img
                    src={`data:image/png;base64,${grafica}`}
                    alt="Fronteras de decisión"
                    className="img-fluid rounded"
                  />
                )}

              </div>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;