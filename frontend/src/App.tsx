import { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import { Upload, Download, Moon, Sun, X, ExternalLink } from 'lucide-react';
import Papa from 'papaparse';

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8001';
const PREDICT_URL = `${API_URL}/api/v1/tickets/predict`;

// Served checkpoint == MLflow run "bert_multitask_v2" (registry: customer_ticket_bert_multitask v2, alias staging).
const MODEL_NAME = 'bert_multitask_v2';
const SERVICES = [
  { name: 'MLflow', url: 'http://localhost:5000/#/experiments/3/runs/aae802d570a34233804d81b41eea6da0' },
  { name: 'Prometheus', url: 'http://localhost:9090/targets' },
  { name: 'Grafana', url: 'http://localhost:3000' },
  { name: 'Kubernetes', url: 'http://localhost:8002/api/v1/namespaces/kubernetes-dashboard/services/https:kubernetes-dashboard:/proxy/' },
];

type ExLang = 'tr' | 'en' | 'de';

// Checked against the live model: each one returns the category/priority in the label.
const EXAMPLES: { lang: ExLang; label: Record<Lang, string>; text: string }[] = [
  { lang: 'tr', label: { tr: 'Laptop dondu', en: 'Frozen laptop' }, text: 'şu anda Asus dizüstü bilgisayarıma bağlanamadığım için çok endişeliyim, sistem tamamen yanıt vermiyor! Son birkaç dakikadır tüm uygulamalar dondu ve ekran mavi hat alıp kapanıyor. Lütfen bu acil durumun nedenini hemen kontrol edip çözmeyi rica ederim.' },
  { lang: 'en', label: { tr: 'Giriş hatası', en: 'Login error' }, text: 'An error occurred during login, which is preventing access. This could be due to recent system updates. Despite clearing the cache and attempting password resets, the issue remains unresolved. Assistance is needed to resolve the login issue.' },
  { lang: 'tr', label: { tr: 'Beklenmedik ücret', en: 'Unexpected charge' }, text: 'Merhaba, Hesabımda son bir saat içinde beklenmedik, fatura dışı bir işlem yansıdı. Bu ücret Turkcell internet paketi kullanımını kapsamıyor çünkü aboneliğim henüz yenilenmedi. Ödemeyi kullandığım kredi kartından yapılan bu tutar acil olarak iptal edilmelidir ve detaylı raporu bekliyorum.' },
  { lang: 'en', label: { tr: 'Fatura tutarsızlığı', en: 'Billing discrepancy' }, text: 'I am facing billing discrepancies for several products. This might be due to recent system updates or integration issues. Despite trying to reconcile transactions and verify my account settings, the issues still persist. Could you please look into this matter and provide a resolution as soon as possible?' },
  { lang: 'tr', label: { tr: 'İade bekliyor', en: 'Waiting for refund' }, text: 'Lenovo ThinkPad ürünlerimi geri gönderdiğimde yaklaşık bir hafta oldu, hâlâ ne olacak diye endişe ediyorum. İademi onaylayan ve para transferi yapacak fatura numarasını verdiğinizde çok mutlu olurum çünkü bu durum benim için acil bir sorun. Lütfen durumu en kısa sürede güncelleyebilir misiniz?' },
  { lang: 'tr', label: { tr: 'Personel politikası', en: 'Staff policy' }, text: 'Merhaba, Mevzuatlar bölümünde çalışanların kişisel cihazları (benim durumumda bir Garmin akıllı saat) kullanımıyla ilgili güncel politikanızı görmek isterdim. Özellikle güvenlik prosedürleriyle uyumlu olup olmadığını da belirtirseniz sevinirim. Teşekkürler.' },
  { lang: 'tr', label: { tr: 'Kurumsal teklif', en: 'Business quote' }, text: "şu anda İzmir'de ofisiniz açılmak üzereyiz ve ekibimize 'Turkcell internet paketi'ni sunacağınız en uygun kurumsal koşulları öğrenmemiz gerekiyor. Özellikle yüksek indirimli giriş seviyesi seçenekleriniz var mı? Bunu sabaha kadar netleştirebilmek için lütfen detaylı liste gönderin." },
  { lang: 'en', label: { tr: 'Bulut kesintisi', en: 'Cloud outage' }, text: 'Support Team, We are currently experiencing a major outage on the cloud platform that is disrupting our SaaS solutions. This interruption is affecting our business functions, and we urgently need assistance to resolve the problem. Kindly provide us with an update on the status and an estimated timeline for recovery. We appreciate your prompt attention to this urgent matter.' },
  { lang: 'en', label: { tr: 'Projektör bağlantısı', en: 'Projector connection' }, text: "We are facing connectivity problems with the BenQ TK850 Projector during presentations. The issue might be related to compatibility conflicts with the projector devices. We have attempted to reboot and reconfigure the network settings, but the problem continues to persist. We need assistance to resolve this issue to prevent any disruptions to our brand's growth efforts." },
  { lang: 'en', label: { tr: 'Ek ücretli fatura', en: 'Extra charges invoice' }, text: 'Received an unexpected invoice with additional charges. This might have occurred due to a billing error or miscommunication. So far, we have reviewed the contract and requested clarification from the billing department. We would appreciate it if you could look into the matter and provide a revised invoice with an explanation of the additional charges.' },
  { lang: 'en', label: { tr: 'Entegrasyon talebi', en: 'Integration request' }, text: 'Request to integrate Adobe Sign and Grammarly into the project management platform. Integration will streamline document signing and proofreading processes, significantly enhancing productivity and efficiency. The combined capabilities will facilitate seamless collaboration, automated workflows, and improved communication among team members.' },
  { lang: 'de', label: { tr: 'Sistem hatası', en: 'System failure' }, text: 'Einen kritischen Systemfehler erlitten, der die Kernfunktionen mehrerer Plattformen, einschließlich Monday.com auf AWS, beeinträchtigt. Der Fehler entstand wahrscheinlich durch unerwartete Serverlast-Peak-Verwendungstage. Die betroffenen Server wurden neu gestartet und vorübergehende Caches geleert, aber der Problemstillstand besteht weiterhin. Das Team arbeitet dringend daran, den Fehler so schnell wie möglich zu beheben.' },
  { lang: 'de', label: { tr: 'Fatura farkı', en: 'Invoice mismatch' }, text: 'Ich habe eine unerwartete Rechnungsabweichung erhalten, die Unsicherheiten bei meinen Konten verursacht hat. Es könnte daran liegen, dass unsere Abonnementerneuerungen nicht korrekt verknüpft wurden. Ich habe bereits meine Rechnungen gründlich durchgesehen und den Support kontaktiert, aber der Fehler bleibt ungeklärt. Ich benötige Hilfe, um die Abweichung schnellstmöglich zu beheben und weitere Komplikationen zu vermeiden.' },
  { lang: 'de', label: { tr: 'Pazarlama entegrasyonu', en: 'Marketing integration' }, text: 'Sehr geehrter Kundendienst, ich bin daran interessiert, die Integration von ActiveCampaign mit PDFfiller durchzuführen, um die Marketingautomatisierung und Markenentwicklung zu optimieren. Könnten Sie mir Details dazu geben, wie die Integration realisiert werden kann? Ich möchte die notwendigen Schritte kennenlernen sowie die potenziellen Vorteile und Herausforderungen verstehen. Vielen Dank im Voraus für Ihre Unterstützung.' },
  { lang: 'de', label: { tr: 'Entegrasyon sorusu', en: 'Integration question' }, text: 'Kontaktieren Sie uns, um mehr über die SaaS-Fähigkeiten zu erfahren, insbesondere in Bezug auf die Integration von WooCommerce und OBS Studio. Könnten Sie mehr Informationen über die Unterstützung und die Dienste der Plattform erhalten? Wir schätzen es, wenn Sie uns über die Einrichtung, Anpassung und die verfügbaren Dokumentationen mit Unterstützungshilfen informieren.' },
];

type Lang = 'tr' | 'en';
type Explain = Record<string, number> | null | undefined;
type Prediction = { text: string; category: string; priority: string; confidence: number; explainability?: Explain; date?: string };

const COPY = {
  tr: {
    product: 'Talep Yönlendirme',
    tagline: 'Müşteri mesajını okur, hangi birime gideceğini ve ne kadar acil olduğunu söyler.',
    single: 'Tek mesaj', batch: 'Dosyadan toplu', history: 'Geçmiş',
    message: 'Müşteri mesajı',
    placeholder: 'Mesajı buraya yapıştırın ya da aşağıdaki örneklerden birini seçin.',
    examples: 'Hızlı test',
    analyze: 'Yönlendir', analyzing: 'Yönlendiriliyor',
    emptyText: 'Bir mesaj yazın ya da örneklerden birini seçin.',
    emptyHint: 'Sonuç burada bir yönlendirme fişi olarak çıkar.',
    routeTo: 'Yönlendirilecek birim',
    priority: 'Öncelik', confidence: 'Model güveni',
    confidenceNote: 'kategori ve önceliğin ortalaması',
    why: 'Kararı en çok etkileyen kelimeler',
    explaining: 'Açıklama hesaplanıyor. SHAP ve LIME CPU üzerinde 10–20 saniye sürer, sonuç yukarıda hazır.',
    noExplain: 'Bu mesaj için belirgin bir kelime katkısı bulunamadı.',
    model: 'Model',
    category: 'Kategori', text: 'Mesaj', date: 'Tarih',
    upload: '.csv veya .txt dosyası seçin',
    uploadHint: 'CSV için "text", "body" ya da "mesaj" sütunu okunur; TXT için her satır bir mesajdır.',
    processing: 'Mesajlar yönlendiriliyor', download: 'Sonuçları CSV indir', another: 'Başka dosya yükle',
    rows: 'mesaj', clear: 'Geçmişi temizle', emptyHistory: 'Henüz yönlendirilen mesaj yok. İlk mesajı "Tek mesaj" sekmesinden gönderin.',
    empty: 'Önce bir mesaj yazın.', serverError: 'API yanıt vermedi. Docker servislerinin çalıştığını kontrol edin.',
    fileError: 'Dosya okunamadı. UTF-8 kodlu bir .csv ya da .txt seçin.',
    apiOk: 'API hazır', apiDown: 'API kapalı', apiLoading: 'Model yükleniyor',
    services: 'Altyapı', theme: 'Temayı değiştir', open: 'Detayı aç',
  },
  en: {
    product: 'Ticket Routing',
    tagline: 'Reads a customer message and says which team should handle it and how urgent it is.',
    single: 'One message', batch: 'Batch from file', history: 'History',
    message: 'Customer message',
    placeholder: 'Paste a message here or pick one of the examples below.',
    examples: 'Quick test',
    analyze: 'Route it', analyzing: 'Routing',
    emptyText: 'Write a message or pick an example.',
    emptyHint: 'The result prints here as a routing slip.',
    routeTo: 'Route to',
    priority: 'Priority', confidence: 'Model confidence',
    confidenceNote: 'average of category and priority',
    why: 'Words that drove the decision',
    explaining: 'Computing the explanation. SHAP and LIME take 10–20 seconds on CPU; the result above is final.',
    noExplain: 'No strong word contribution found for this message.',
    model: 'Model',
    category: 'Category', text: 'Message', date: 'Date',
    upload: 'Choose a .csv or .txt file',
    uploadHint: 'CSV reads a "text", "body" or "message" column; TXT treats each line as a message.',
    processing: 'Routing messages', download: 'Download results as CSV', another: 'Upload another file',
    rows: 'messages', clear: 'Clear history', emptyHistory: 'No routed messages yet. Send the first one from "One message".',
    empty: 'Write a message first.', serverError: 'The API did not respond. Check that the Docker services are running.',
    fileError: 'Could not read the file. Choose a UTF-8 .csv or .txt.',
    apiOk: 'API ready', apiDown: 'API down', apiLoading: 'Model loading',
    services: 'Infrastructure', theme: 'Toggle theme', open: 'Open details',
  },
};

const TR_LABELS: Record<string, string> = {
  'Account Management': 'Hesap ve personel', 'Billing': 'Fatura ve ödeme', 'General Inquiry': 'Genel bilgi',
  'Refund': 'İade', 'Technical Issue': 'Teknik sorun',
  critical: 'Kritik', high: 'Yüksek', medium: 'Orta', low: 'Düşük',
};
const EN_LABELS: Record<string, string> = { critical: 'Critical', high: 'High', medium: 'Medium', low: 'Low' };

const PRIORITY_BG: Record<string, string> = {
  critical: 'bg-p-critical', high: 'bg-p-high', medium: 'bg-p-medium', low: 'bg-p-low',
};
const PRIORITY_TEXT: Record<string, string> = {
  critical: 'text-p-critical', high: 'text-p-high', medium: 'text-p-medium', low: 'text-p-low',
};

function errorMessage(err: any, fallback: string) {
  const d = err?.response?.data?.detail;
  if (Array.isArray(d)) return d[0]?.msg || fallback;
  return typeof d === 'string' ? d : fallback;
}

function App() {
  const [lang, setLang] = useState<Lang>('tr');
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [tab, setTab] = useState<'single' | 'batch' | 'history'>('single');
  const [health, setHealth] = useState<'checking' | 'ok' | 'loading' | 'down'>('checking');

  const [text, setText] = useState('');
  const [exLang, setExLang] = useState<ExLang>('tr');
  const [loading, setLoading] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState('');
  const requestId = useRef(0);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [batch, setBatch] = useState<Prediction[]>([]);
  const [batchErrors, setBatchErrors] = useState(0);
  const [progress, setProgress] = useState({ current: 0, total: 0 });
  const [isBatching, setIsBatching] = useState(false);

  const [modal, setModal] = useState<(Prediction & { loadingExplain?: boolean }) | null>(null);
  const [history, setHistory] = useState<Prediction[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('ticketHistory') || '[]');
    } catch {
      return [];
    }
  });

  const t = COPY[lang];
  const label = (v: string) => (lang === 'tr' ? TR_LABELS[v] : EN_LABELS[v]) || v;

  useEffect(() => localStorage.setItem('ticketHistory', JSON.stringify(history)), [history]);
  useEffect(() => { document.documentElement.classList.toggle('dark', theme === 'dark'); }, [theme]);
  useEffect(() => { document.documentElement.lang = lang; }, [lang]);

  useEffect(() => {
    const check = () =>
      axios.get(`${API_URL}/health`, { timeout: 4000 })
        .then(r => setHealth(r.data?.model_loaded ? 'ok' : 'loading'))
        .catch(() => setHealth('down'));
    check();
    const id = setInterval(check, 15000);
    return () => clearInterval(id);
  }, []);

  // Keep every copy of a message (history, batch rows) in sync once its explanation arrives.
  const storeExplanation = (msg: string, explainability: Explain) => {
    setHistory(prev => prev.map(h => (h.text === msg ? { ...h, explainability } : h)));
    setBatch(prev => prev.map(b => (b.text === msg ? { ...b, explainability } : b)));
  };

  const handleAnalyze = async () => {
    const msg = text.trim();
    if (!msg) {
      setError(t.empty);
      return;
    }
    const id = ++requestId.current;
    setError('');
    setLoading(true);
    setExplaining(false);
    try {
      // Fast path first: the prediction is ~50 ms, SHAP on CPU is several seconds.
      const res = await axios.post(PREDICT_URL, { text: msg });
      if (id !== requestId.current) return;
      const pred: Prediction = { text: msg, ...res.data, explainability: undefined, date: new Date().toISOString() };
      setResult(pred);
      setHistory(prev => [pred, ...prev].slice(0, 15));
      setLoading(false);

      setExplaining(true);
      const ex = await axios.post(PREDICT_URL, { text: msg, explain: true });
      if (id !== requestId.current) return;
      setResult(prev => (prev ? { ...prev, explainability: ex.data.explainability } : prev));
      storeExplanation(msg, ex.data.explainability);
    } catch (err) {
      if (id === requestId.current) {
        setError(errorMessage(err, t.serverError));
        // A failed explain call must not leave the slip stuck on "computing".
        setResult(prev => (prev && prev.explainability === undefined ? { ...prev, explainability: null } : prev));
      }
    } finally {
      if (id === requestId.current) {
        setLoading(false);
        setExplaining(false);
      }
    }
  };

  const openModal = (p: Prediction) => {
    setModal({ ...p, loadingExplain: p.explainability === undefined });
    if (p.explainability !== undefined) return;
    axios.post(PREDICT_URL, { text: p.text, explain: true })
      .then(res => {
        setModal(prev => (prev?.text === p.text ? { ...prev, explainability: res.data.explainability, loadingExplain: false } : prev));
        storeExplanation(p.text, res.data.explainability);
      })
      .catch(() => setModal(prev => (prev?.text === p.text ? { ...prev, explainability: null, loadingExplain: false } : prev)));
  };

  const processBatchFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsBatching(true);
    setBatch([]);
    setBatchErrors(0);
    setError('');
    try {
      const content = await file.text();
      let lines: string[] = [];
      if (file.name.toLowerCase().endsWith('.csv')) {
        const parsed = Papa.parse<Record<string, string>>(content, { header: true, skipEmptyLines: true });
        const cols = parsed.meta.fields || [];
        const col = cols.find(c => ['body', 'text', 'message', 'description', 'talepler', 'mesaj', 'icerik'].includes(c.trim().toLowerCase())) || cols[0];
        lines = parsed.data.map(row => row[col]).filter(v => v && String(v).trim());
      } else {
        lines = content.split('\n').filter(l => l.trim());
      }
      setProgress({ current: 0, total: lines.length });

      const rows: Prediction[] = [];
      for (let i = 0; i < lines.length; i++) {
        setProgress({ current: i + 1, total: lines.length });
        const msg = lines[i].trim().substring(0, 5000);
        try {
          const res = await axios.post(PREDICT_URL, { text: msg });
          const pred: Prediction = { text: msg, ...res.data, explainability: undefined, date: new Date().toISOString() };
          rows.push(pred);
          setHistory(prev => [pred, ...prev].slice(0, 15));
        } catch {
          setBatchErrors(n => n + 1);
        }
        setBatch([...rows]);
      }
    } catch {
      setError(t.fileError);
    } finally {
      setIsBatching(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const downloadCSV = () => {
    const csv = Papa.unparse(batch.map(b => ({
      text: b.text, category: b.category, priority: b.priority, confidence: `${(b.confidence * 100).toFixed(1)}%`,
    })));
    // BOM so Excel opens Turkish characters correctly.
    const url = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8;' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'yonlendirme_sonuclari.csv';
    link.click();
    URL.revokeObjectURL(url);
  };

  const healthDot = { ok: 'bg-p-medium', loading: 'bg-p-high', down: 'bg-p-critical', checking: 'bg-p-low' }[health];
  const healthText = { ok: t.apiOk, loading: t.apiLoading, down: t.apiDown, checking: '…' }[health];

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="border-b border-rule bg-sheet">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-8 gap-y-3 px-5 py-4 sm:px-8">
          <div className="mr-auto">
            <h1 className="font-display text-3xl font-bold leading-none tracking-tight">{t.product}</h1>
            <p className="mt-1 text-sm text-muted">{t.tagline}</p>
          </div>

          <nav aria-label={t.services} className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
            <span className="text-muted">{t.services}:</span>
            {SERVICES.map(s => (
              <a key={s.name} href={s.url} target="_blank" rel="noreferrer"
                 className="inline-flex items-center gap-1 font-bold text-route underline-offset-4 hover:underline">
                {s.name}<ExternalLink className="h-3.5 w-3.5" aria-hidden />
              </a>
            ))}
          </nav>

          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-2 text-sm" role="status">
              <span className={`h-2.5 w-2.5 rounded-full ${healthDot}`} aria-hidden />
              {healthText}
            </span>
            <div className="flex overflow-hidden rounded border border-rule text-sm font-bold">
              {(['tr', 'en'] as Lang[]).map(l => (
                <button key={l} onClick={() => setLang(l)} aria-pressed={lang === l}
                        className={`cursor-pointer px-2.5 py-1 ${lang === l ? 'bg-ink text-sheet' : 'text-muted hover:text-ink'}`}>
                  {l.toUpperCase()}
                </button>
              ))}
            </div>
            <button onClick={() => setTheme(th => (th === 'light' ? 'dark' : 'light'))} title={t.theme} aria-label={t.theme}
                    className="cursor-pointer rounded border border-rule p-1.5 text-muted hover:text-ink">
              {theme === 'light' ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </button>
          </div>
        </div>

        <div className="mx-auto flex max-w-7xl gap-6 px-5 sm:px-8" role="tablist">
          {([['single', t.single], ['batch', t.batch], ['history', `${t.history} (${history.length})`]] as const).map(([key, name]) => (
            <button key={key} role="tab" aria-selected={tab === key} onClick={() => setTab(key)}
                    className={`-mb-px cursor-pointer border-b-[3px] pb-2.5 pt-1 text-[15px] font-bold ${tab === key ? 'border-route text-ink' : 'border-transparent text-muted hover:text-ink'}`}>
              {name}
            </button>
          ))}
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-5 py-8 sm:px-8">
        {tab === 'single' && (
          <div className="grid items-start gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
            <section>
              <label htmlFor="msg" className="mb-2 block text-[15px] font-bold">{t.message}</label>
              <textarea id="msg" value={text} onChange={e => setText(e.target.value)} placeholder={t.placeholder}
                        onKeyDown={e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) handleAnalyze(); }}
                        className="block h-56 w-full resize-y rounded-md border border-rule bg-sheet p-4 text-[17px] leading-relaxed placeholder:text-muted focus:border-route focus:outline-none" />

              <div className="mt-4 flex flex-wrap items-center gap-4">
                <button onClick={handleAnalyze} disabled={loading}
                        className="cursor-pointer rounded-md bg-route px-6 py-3 text-[17px] font-bold text-route-ink hover:opacity-90 disabled:cursor-wait disabled:opacity-60">
                  {loading ? `${t.analyzing}…` : t.analyze}
                </button>
                <span className="text-sm text-muted">Ctrl + Enter</span>
              </div>
              {error && <p role="alert" className="mt-4 border-l-4 border-p-critical bg-sheet px-4 py-3 text-[15px]">{error}</p>}

              <div className="mb-3 mt-8 flex items-center gap-4">
                <h2 className="text-[15px] font-bold">{t.examples}</h2>
                <div className="flex overflow-hidden rounded border border-rule text-sm font-bold" role="group" aria-label={t.examples}>
                  {(['tr', 'en', 'de'] as ExLang[]).map(l => (
                    <button key={l} onClick={() => setExLang(l)} aria-pressed={exLang === l}
                            className={`cursor-pointer px-2.5 py-1 ${exLang === l ? 'bg-ink text-sheet' : 'bg-sheet text-muted hover:text-ink'}`}>
                      {l.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                {EXAMPLES.filter(ex => ex.lang === exLang).map(ex => (
                  <button key={ex.label.en} onClick={() => { setText(ex.text); setError(''); }}
                          className={`cursor-pointer rounded-full border px-3 py-1.5 text-sm ${text === ex.text ? 'border-route bg-route text-route-ink' : 'border-rule bg-sheet hover:border-route'}`}>
                    {ex.label[lang]}
                  </button>
                ))}
              </div>
            </section>

            <section aria-live="polite">
              {result ? (
                <RoutingSlip key={result.date} p={result} explaining={explaining} t={t} label={label} />
              ) : (
                <div className="rounded-md border-2 border-dashed border-rule px-8 py-16 text-center">
                  <p className="font-display text-2xl font-bold">{t.emptyText}</p>
                  <p className="mt-2 text-muted">{t.emptyHint}</p>
                </div>
              )}
            </section>
          </div>
        )}

        {tab === 'batch' && (
          <section>
            <input type="file" accept=".csv,.txt" ref={fileInputRef} className="hidden" onChange={processBatchFile} />
            {error && <p role="alert" className="mb-4 border-l-4 border-p-critical bg-sheet px-4 py-3 text-[15px]">{error}</p>}

            {!isBatching && batch.length === 0 && (
              <button onClick={() => fileInputRef.current?.click()}
                      className="flex w-full cursor-pointer flex-col items-center rounded-md border-2 border-dashed border-rule bg-sheet px-6 py-16 hover:border-route">
                <Upload className="mb-3 h-8 w-8 text-route" aria-hidden />
                <span className="font-display text-2xl font-bold">{t.upload}</span>
                <span className="mt-2 max-w-xl text-center text-muted">{t.uploadHint}</span>
              </button>
            )}

            {isBatching && (
              <div className="rounded-md border border-rule bg-sheet px-6 py-10">
                <p className="font-display text-2xl font-bold">{t.processing}: {progress.current} / {progress.total}</p>
                <div className="mt-4 h-2 overflow-hidden rounded bg-paper">
                  <div className="h-full bg-route transition-[width]" style={{ width: `${progress.total ? (progress.current / progress.total) * 100 : 0}%` }} />
                </div>
              </div>
            )}

            {!isBatching && batch.length > 0 && (
              <>
                <div className="mb-4 flex flex-wrap items-center gap-4">
                  <p className="mr-auto text-[15px]">
                    <strong>{batch.length}</strong> {t.rows}
                    {batchErrors > 0 && <span className="text-p-critical"> ({batchErrors} ✕)</span>}
                  </p>
                  <button onClick={() => fileInputRef.current?.click()} className="cursor-pointer text-[15px] font-bold text-route underline-offset-4 hover:underline">{t.another}</button>
                  <button onClick={downloadCSV} className="inline-flex cursor-pointer items-center gap-2 rounded-md bg-route px-4 py-2 font-bold text-route-ink hover:opacity-90">
                    <Download className="h-4 w-4" aria-hidden /> {t.download}
                  </button>
                </div>
                <ResultTable rows={batch} t={t} label={label} onOpen={openModal} />
              </>
            )}
          </section>
        )}

        {tab === 'history' && (
          <section>
            {history.length === 0 ? (
              <p className="rounded-md border-2 border-dashed border-rule px-6 py-12 text-center text-muted">{t.emptyHistory}</p>
            ) : (
              <>
                <div className="mb-4 flex items-center">
                  <p className="mr-auto text-[15px]"><strong>{history.length}</strong> {t.rows}</p>
                  <button onClick={() => setHistory([])} className="cursor-pointer text-[15px] font-bold text-p-critical underline-offset-4 hover:underline">{t.clear}</button>
                </div>
                <ResultTable rows={history} t={t} label={label} onOpen={openModal} showDate lang={lang} />
              </>
            )}
          </section>
        )}
      </main>

      {modal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-ink/50 p-4" onClick={() => setModal(null)}>
          <div role="dialog" aria-modal="true" className="relative max-h-[90vh] w-full max-w-2xl overflow-y-auto thin-scroll" onClick={e => e.stopPropagation()}>
            <button onClick={() => setModal(null)} aria-label="Kapat / Close" autoFocus
                    className="absolute right-3 top-5 z-10 cursor-pointer rounded p-1.5 text-muted hover:bg-paper hover:text-ink">
              <X className="h-5 w-5" />
            </button>
            <RoutingSlip p={modal} explaining={!!modal.loadingExplain} t={t} label={label} showText />
          </div>
        </div>
      )}
    </div>
  );
}

type SlipProps = { p: Prediction; explaining: boolean; t: typeof COPY['tr']; label: (v: string) => string; showText?: boolean };

function RoutingSlip({ p, explaining, t, label, showText }: SlipProps) {
  // Hide near-zero LIME words ("der", "the") that would render as empty bars.
  const words = Object.entries(p.explainability || {}).filter(([, v]) => v >= 0.01).sort((a, b) => b[1] - a[1]);
  const max = words[0]?.[1] || 1;
  return (
    <article className="slip-print rounded-b-md bg-sheet shadow-[0_1px_0_var(--rule),0_12px_32px_-18px_rgba(24,33,43,0.35)]">
      <div className="perforation bg-sheet" aria-hidden />
      <div className="px-7 pb-6 pt-4">
        <p className="text-[15px] text-muted">{t.routeTo}</p>
        <p className="font-display text-5xl font-bold leading-[1.05] tracking-tight sm:text-6xl">{label(p.category)}</p>

        <div className="mt-6 flex flex-wrap items-end gap-x-10 gap-y-4 border-t border-rule pt-5">
          <div>
            <p className="mb-1.5 text-[15px] text-muted">{t.priority}</p>
            <span className={`priority-tag font-display text-2xl font-bold ${PRIORITY_BG[p.priority] || 'bg-p-low'}`}>{label(p.priority)}</span>
          </div>
          <div className="min-w-48 flex-1">
            <p className="mb-1.5 text-[15px] text-muted">
              {t.confidence} <span className="text-sm">({t.confidenceNote})</span>
            </p>
            <div className="flex items-center gap-3">
              <span className="font-display text-3xl font-bold tabular-nums">{(p.confidence * 100).toFixed(1)}%</span>
              <div className="h-2 flex-1 rounded bg-paper">
                <div className="h-full rounded bg-ink" style={{ width: `${p.confidence * 100}%` }} />
              </div>
            </div>
          </div>
        </div>
      </div>

      {showText && (
        <div className="border-t border-dashed border-rule px-7 py-5">
          <p className="mb-2 text-[15px] text-muted">{t.text}</p>
          <p className="whitespace-pre-wrap text-[16px] leading-relaxed">{p.text}</p>
        </div>
      )}

      <div className="border-t border-dashed border-rule px-7 py-5">
        <p className="mb-3 text-[15px] font-bold">{t.why}</p>
        {explaining || p.explainability === undefined ? (
          <p className="animate-pulse text-muted">{t.explaining}</p>
        ) : words.length === 0 ? (
          <p className="text-muted">{t.noExplain}</p>
        ) : (
          <ul className="space-y-2">
            {words.map(([key, score]) => {
              const [, word, method] = key.match(/^(.*?)\s*(?:\((\w+)\))?$/) || [key, key, ''];
              return (
                <li key={key} className="grid grid-cols-[minmax(6rem,10rem)_1fr_3.5rem] items-center gap-3">
                  <span className="truncate font-bold" title={key}>{word}</span>
                  <span className="h-3 rounded-sm bg-paper">
                    <span className={`block h-full rounded-sm ${method === 'LIME' ? 'bg-p-medium' : 'bg-route'}`} style={{ width: `${(score / max) * 100}%` }} />
                  </span>
                  <span className="text-right text-sm tabular-nums text-muted">{score.toFixed(2)}</span>
                </li>
              );
            })}
          </ul>
        )}
        {words.length > 0 && (
          <p className="mt-3 text-sm text-muted">
            {[...new Set(words.map(([k]) => k.match(/\((\w+)\)$/)?.[1]).filter(Boolean))].join(' + ')}
          </p>
        )}
      </div>

      <p className="border-t border-rule px-7 py-3 text-sm text-muted">{t.model}: {MODEL_NAME}</p>
    </article>
  );
}

type TableProps = { rows: Prediction[]; t: typeof COPY['tr']; label: (v: string) => string; onOpen: (p: Prediction) => void; showDate?: boolean; lang?: Lang };

function ResultTable({ rows, t, label, onOpen, showDate, lang }: TableProps) {
  return (
    <div className="overflow-x-auto rounded-md border border-rule bg-sheet">
      <table className="w-full min-w-[720px] table-fixed text-left text-[15px]">
        <thead className="border-b border-rule text-muted">
          <tr>
            <th className="w-[52%] px-5 py-3 font-bold">{t.text}</th>
            <th className="w-[18%] px-5 py-3 font-bold">{t.category}</th>
            <th className="w-[13%] px-5 py-3 font-bold">{t.priority}</th>
            <th className="w-[17%] px-5 py-3 font-bold">{showDate ? t.date : t.confidence}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={`${r.date}-${i}`} className="border-b border-rule last:border-0 hover:bg-paper/60">
              <td className="px-5 py-3">
                <button onClick={() => onOpen(r)} title={t.open} className="block w-full cursor-pointer truncate text-left hover:text-route hover:underline">
                  {r.text}
                </button>
              </td>
              <td className="truncate px-5 py-3 font-bold">{label(r.category)}</td>
              <td className={`px-5 py-3 font-bold ${PRIORITY_TEXT[r.priority] || ''}`}>
                <span className={`mr-2 inline-block h-2.5 w-2.5 rounded-full align-middle ${PRIORITY_BG[r.priority] || 'bg-p-low'}`} aria-hidden />
                {label(r.priority)}
              </td>
              <td className="px-5 py-3 tabular-nums text-muted">
                {showDate && r.date ? new Date(r.date).toLocaleString(lang === 'tr' ? 'tr-TR' : 'en-US') : `${(r.confidence * 100).toFixed(1)}%`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default App;
