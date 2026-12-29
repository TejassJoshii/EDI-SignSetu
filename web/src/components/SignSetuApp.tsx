'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import DarkVeil from './DarkVeil';
import StaggeredMenu, { StaggeredMenuItem } from './StaggeredMenu';
import catalogData from '../data/islCatalog.json';

type SectionId = 'studio' | 'dictionary' | 'architecture' | 'deploy';

interface CatalogItem {
  gloss: string;
  english: string;
  marathi: string;
  sources: string[];
  clips: number;
}

const MENU_ITEMS: StaggeredMenuItem[] = [
  { id: 'studio', label: 'Live Studio', sub: 'Webcam & HF Spaces Translator' },
  { id: 'dictionary', label: 'Sign Dictionary', sub: '238 Signs & Bilingual Phrases' },
  { id: 'architecture', label: 'Model Specs', sub: '272-Dim BiGRU + CTC Metrics' },
  { id: 'deploy', label: 'HF Spaces Setup', sub: 'Connect Streamlit Inference Backend' },
];

const DEFAULT_HF_SPACE = process.env.NEXT_PUBLIC_HF_SPACE_URL || '';

function normalizeSpaceEmbedUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '');
  if (!trimmed) return '';
  const match = trimmed.match(/^https?:\/\/huggingface\.co\/spaces\/([^/]+)\/([^/?#]+)/i);
  if (match) {
    const slug = `${match[1]}-${match[2]}`.toLowerCase().replace(/[^a-z0-9-]/g, '-');
    return `https://${slug}.hf.space/?__theme=dark`;
  }
  if (/^https?:\/\//i.test(trimmed)) {
    return trimmed;
  }
  return `https://${trimmed}`;
}

export default function SignSetuApp() {
  const [section, setSection] = useState<SectionId>('studio');
  const [rawSpaceUrl, setRawSpaceUrl] = useState(DEFAULT_HF_SPACE);
  const [activeSpaceUrl, setActiveSpaceUrl] = useState(() => normalizeSpaceEmbedUrl(DEFAULT_HF_SPACE));

  // Dictionary state
  const [query, setQuery] = useState('');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'vid61' | 'islvt' | 'cslrt'>('all');

  // Local webcam framing check state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [camActive, setCamActive] = useState(false);
  const [camError, setCamError] = useState('');
  const [mirrorCam, setMirrorCam] = useState(true);

  useEffect(() => {
    if (DEFAULT_HF_SPACE) return;
    try {
      const saved = window.localStorage.getItem('signsetu_hf_space_url') || '';
      if (saved) {
        setRawSpaceUrl(saved);
        setActiveSpaceUrl(normalizeSpaceEmbedUrl(saved));
      }
    } catch {
      // Ignore storage access errors in private browsing.
    }
  }, []);

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, []);

  const catalog = (catalogData.items as CatalogItem[]) || [];

  const filteredCatalog = useMemo(() => {
    const q = query.trim().toLowerCase();
    return catalog.filter((item) => {
      if (sourceFilter !== 'all' && !item.sources.includes(sourceFilter)) return false;
      if (!q) return true;
      return (
        item.english.toLowerCase().includes(q) ||
        item.gloss.toLowerCase().includes(q) ||
        item.marathi.toLowerCase().includes(q)
      );
    });
  }, [catalog, query, sourceFilter]);

  const handleSaveSpace = (e: React.FormEvent) => {
    e.preventDefault();
    const embed = normalizeSpaceEmbedUrl(rawSpaceUrl);
    setActiveSpaceUrl(embed);
    try {
      window.localStorage.setItem('signsetu_hf_space_url', rawSpaceUrl.trim());
    } catch {
      // Ignore storage access errors.
    }
  };

  const toggleLocalCamera = async () => {
    if (camActive) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      setCamActive(false);
      return;
    }
    setCamError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setCamActive(true);
    } catch (err) {
      setCamError(err instanceof Error ? err.message : 'Unable to access webcam.');
    }
  };

  const speakEnglish = (text: string) => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 0.96;
    window.speechSynthesis.speak(u);
  };

  return (
    <>
      <div className="ss-bg-fixed">
        <DarkVeil
          color="#6b12ff"
          speed={0.5}
          scale={1.08}
          flow={1.05}
          warp={0.1}
          variation={2}
          brightness={0.9}
          sheen={0.38}
          glow={0.48}
          grain={0.03}
          quality={0.5}
          mouseInteraction={true}
          mouseStrength={1.0}
          intro={true}
          opacity={0.92}
        />
      </div>

      <StaggeredMenu
        items={MENU_ITEMS}
        activeId={section}
        onSelect={(id) => setSection(id as SectionId)}
        socialItems={[
          { label: 'GitHub Repo', link: 'https://github.com/TejassJoshii/EDI-SignSetu' },
          ...(activeSpaceUrl ? [{ label: 'Open HF Space', link: activeSpaceUrl }] : []),
        ]}
        statusTag={activeSpaceUrl ? 'HF SPACE CONNECTED' : 'VERCEL EDGE UI'}
      />

      <main className="ss-main">
        <section className="ss-hero">
          <div className="ss-eyebrow">INDIAN SIGN LANGUAGE · REAL-TIME TRANSLATION PLATFORM</div>
          <h1 className="ss-title">
            <span className="ss-title-icon">🤟</span>
            <span>SignSetu</span>
          </h1>
          <p className="ss-subtitle">
            Real-time Indian Sign Language to English &amp; Marathi translation
          </p>
          <div className="ss-badges">
            <span className="ss-badge ss-badge-gold">{catalogData.totalClasses} ISL Classes &amp; Sentences</span>
            <span className="ss-badge">{catalogData.totalClips.toLocaleString()} Annotated Clips</span>
            <span className="ss-badge">272-Dim View-Invariant Features</span>
            <span className="ss-badge">77.9% Val · 99.2% Everyday 61-Class</span>
          </div>

          <div className="ss-marquee-wrap">
            <div className="ss-marquee-track">
              <span>NEXT.JS VERCEL EDGE INTERFACE</span>
              <span className="ss-dot" />
              <span>HUGGING FACE SPACES STREAMLIT + TENSORFLOW ENGINE</span>
              <span className="ss-dot" />
              <span>272-DIM VIEW-INVARIANT POSE + HANDS</span>
              <span className="ss-dot" />
              <span>CTC BEAM SEARCH + BILINGUAL PHRASE DECODING</span>
              <span className="ss-dot" />
              <span>NEXT.JS VERCEL EDGE INTERFACE</span>
              <span className="ss-dot" />
              <span>HUGGING FACE SPACES STREAMLIT + TENSORFLOW ENGINE</span>
              <span className="ss-dot" />
              <span>272-DIM VIEW-INVARIANT POSE + HANDS</span>
              <span className="ss-dot" />
              <span>CTC BEAM SEARCH + BILINGUAL PHRASE DECODING</span>
            </div>
          </div>
        </section>

        <nav className="ss-tabs" aria-label="Workspace Sections">
          <button type="button" className="ss-tab" data-active={section === 'studio'} onClick={() => setSection('studio')}>
            Live Translator Studio
          </button>
          <button
            type="button"
            className="ss-tab"
            data-active={section === 'dictionary'}
            onClick={() => setSection('dictionary')}
          >
            238-Class ISL Dictionary
          </button>
          <button
            type="button"
            className="ss-tab"
            data-active={section === 'architecture'}
            onClick={() => setSection('architecture')}
          >
            Model &amp; Accuracy
          </button>
          <button type="button" className="ss-tab" data-active={section === 'deploy'} onClick={() => setSection('deploy')}>
            HF Spaces Bridge
          </button>
        </nav>

        {section === 'studio' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            <div className="ss-card">
              <div className="ss-card-label">Inference Backend Connection · Hugging Face Spaces</div>
              <h2 className="ss-heading" style={{ fontSize: '1.3rem' }}>
                Connect Live Streamlit + TensorFlow Translator
              </h2>
              <form
                onSubmit={handleSaveSpace}
                style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}
              >
                <input
                  type="url"
                  className="ss-input"
                  style={{ flex: '1 1 340px' }}
                  value={rawSpaceUrl}
                  onChange={(e) => setRawSpaceUrl(e.target.value)}
                  placeholder="https://huggingface.co/spaces/your-username/signsetu or https://your-username-signsetu.hf.space"
                />
                <button type="submit" className="ss-btn-primary">
                  Connect Live Space
                </button>
                {activeSpaceUrl && (
                  <a href={activeSpaceUrl} target="_blank" rel="noopener noreferrer" className="ss-btn-secondary">
                    Open in New Tab
                  </a>
                )}
              </form>
            </div>

            {activeSpaceUrl ? (
              <div className="ss-card" style={{ padding: '1rem' }}>
                <div className="ss-card-label" style={{ marginBottom: '0.7rem' }}>
                  Embedded Live Streamlit Translator &amp; Admin Studio
                </div>
                <iframe
                  src={activeSpaceUrl}
                  className="ss-iframe"
                  allow="camera; microphone; clipboard-read; clipboard-write"
                  title="SignSetu Hugging Face Space"
                />
              </div>
            ) : (
              <div className="ss-grid-2">
                <div className="ss-card">
                  <div className="ss-card-label">Browser Framing Preview</div>
                  <h3 className="ss-heading" style={{ fontSize: '1.22rem' }}>
                    Verify Webcam Framing Before Translating
                  </h3>
                  <p style={{ color: '#cbd5e1', lineHeight: 1.6, marginTop: 0 }}>
                    Sit back enough so your head, chest, and both hands stay visible in frame, then connect your
                    Hugging Face Space above for real-time MediaPipe + BiGRU translation.
                  </p>
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    className="ss-video"
                    style={{ transform: mirrorCam ? 'scaleX(-1)' : 'none' }}
                  />
                  {camError && <p style={{ color: '#fda4af', fontSize: '0.88rem' }}>{camError}</p>}
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.65rem', marginTop: '0.85rem' }}>
                    <button type="button" className="ss-btn-primary" onClick={toggleLocalCamera}>
                      {camActive ? 'Stop Webcam Preview' : 'Start Webcam Preview'}
                    </button>
                    <button
                      type="button"
                      className="ss-btn-secondary"
                      onClick={() => setMirrorCam((m) => !m)}
                    >
                      Mirror: {mirrorCam ? 'On' : 'Off'}
                    </button>
                  </div>
                </div>

                <div className="ss-card">
                  <div className="ss-card-label">Quick Launch Checklist</div>
                  <h3 className="ss-heading" style={{ fontSize: '1.22rem' }}>
                    Link Your Hugging Face Space URL
                  </h3>
                  <ol style={{ color: '#e2e8f0', lineHeight: 1.75, paddingLeft: '1.25rem', margin: '0.4rem 0 1.2rem 0' }}>
                    <li>
                      Create a new Space on <strong>huggingface.co/new-space</strong> choosing <strong>Docker</strong>{' '}
                      or <strong>Streamlit</strong> SDK and link <code>TejassJoshii/EDI-SignSetu</code>.
                    </li>
                    <li>
                      Root deployment files (<code>Dockerfile</code>, <code>streamlit_app.py</code>,{' '}
                      <code>requirements.txt</code>, <code>packages.txt</code>) are ready in your repo.
                    </li>
                    <li>
                      Once the Space status turns <strong>Running</strong>, paste its URL into the field above (or set{' '}
                      <code>NEXT_PUBLIC_HF_SPACE_URL</code> in Vercel Project Environment Variables).
                    </li>
                  </ol>
                  <button type="button" className="ss-btn-primary" onClick={() => setSection('deploy')}>
                    View Full Setup Details
                  </button>
                </div>
              </div>
            )}
          </div>
        )}

        {section === 'dictionary' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.1rem' }}>
            <div className="ss-card">
              <div className="ss-card-label">Verified Corpus Catalog · {catalog.length} Classes</div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}>
                <input
                  type="search"
                  className="ss-input"
                  style={{ flex: '1 1 280px' }}
                  placeholder="Search English sentence, Marathi text, or ISL gloss word..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                {(['all', 'vid61', 'islvt', 'cslrt'] as const).map((src) => (
                  <button
                    key={src}
                    type="button"
                    className="ss-tab"
                    data-active={sourceFilter === src}
                    onClick={() => setSourceFilter(src)}
                  >
                    {src === 'all' ? 'All Sources' : src.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>

            <div className="ss-grid-3">
              {filteredCatalog.slice(0, 60).map((item) => (
                <div key={item.gloss} className="ss-card" style={{ padding: '1.15rem 1.25rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem' }}>
                    <span className="ss-card-label" style={{ marginBottom: 0 }}>
                      {item.sources.join(' + ').toUpperCase()} · {item.clips} clips
                    </span>
                    <button
                      type="button"
                      className="ss-btn-secondary"
                      style={{ padding: '0.26rem 0.65rem', fontSize: '0.75rem' }}
                      onClick={() => speakEnglish(item.english)}
                    >
                      Speak
                    </button>
                  </div>
                  <div
                    style={{
                      fontFamily: 'var(--font-syne), sans-serif',
                      fontSize: '1.22rem',
                      fontWeight: 700,
                      color: '#fffbeb',
                      marginTop: '0.45rem',
                    }}
                  >
                    {item.english}
                  </div>
                  {item.marathi && (
                    <div style={{ color: '#fde68a', fontSize: '1rem', fontWeight: 600, marginTop: '0.2rem' }}>
                      {item.marathi}
                    </div>
                  )}
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.65rem' }}>
                    {item.gloss.split(' ').map((tok, i) => (
                      <span key={`${tok}-${i}`} className="ss-pill">
                        {tok}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
            {filteredCatalog.length > 60 && (
              <p style={{ color: '#a5b4fc', textAlign: 'center', fontSize: '0.9rem' }}>
                Showing 60 of {filteredCatalog.length} matching phrases — narrow your search query to filter further.
              </p>
            )}
          </div>
        )}

        {section === 'architecture' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.15rem' }}>
            <div className="ss-grid-4">
              {[
                { label: 'Held-Out Val Acc', val: '77.9%', sub: '183 / 235 clips exact' },
                { label: 'Held-Out Test Acc', val: '77.4%', sub: '181 / 234 clips exact' },
                { label: '61 Everyday Signs', val: '99.2%', sub: 'vid61 greeting & phrase scope' },
                { label: 'Feature Dimension', val: '272-D', sub: 'Yaw-aligned & torso-scaled' },
              ].map((m) => (
                <div key={m.label} className="ss-card" style={{ borderTop: '2px solid rgba(251, 191, 36, 0.72)' }}>
                  <div className="ss-card-label">{m.label}</div>
                  <div
                    style={{
                      fontFamily: 'var(--font-syne), sans-serif',
                      fontSize: '2rem',
                      fontWeight: 800,
                      color: '#fde68a',
                    }}
                  >
                    {m.val}
                  </div>
                  <div style={{ color: '#cbd5e1', fontSize: '0.84rem', marginTop: '0.2rem' }}>{m.sub}</div>
                </div>
              ))}
            </div>

            <div className="ss-grid-2">
              <div className="ss-card">
                <div className="ss-card-label">Feature Pipeline</div>
                <h3 className="ss-heading">View-Invariant Holistic Normalization</h3>
                <p style={{ color: '#e2e8f0', lineHeight: 1.65 }}>
                  MediaPipe Holistic extracts 1,633 raw pose, face, and hand coordinates at 30 FPS. Our{' '}
                  <code>extract_view_invariant_features</code> normalizes shoulder width to unit torso scale, rotates to
                  frontal yaw alignment, tracks wrist-relative hand articulation, computes temporal velocities, and feeds
                  272 features into a Multi-Task Conv1D + Bidirectional GRU backbone.
                </p>
              </div>
              <div className="ss-card">
                <div className="ss-card-label">Dual-Head Decoding</div>
                <h3 className="ss-heading">CTC Beam Search + Attention Sentence Head</h3>
                <p style={{ color: '#e2e8f0', lineHeight: 1.65 }}>
                  Predictions fuse CTC sequence alignment (`0.45 * norm_ctc`) with attention-pooled sentence
                  classification (`0.55 * sent_nll`) plus token-overlap confidence guarding so low-overlap guesses are
                  surfaced transparently instead of overwriting user signs.
                </p>
              </div>
            </div>
          </div>
        )}

        {section === 'deploy' && (
          <div className="ss-card">
            <div className="ss-card-label">Hybrid Architecture · Vercel + Hugging Face Spaces</div>
            <h2 className="ss-heading">Hugging Face Spaces Backend Deployment Guide</h2>
            <p style={{ color: '#e2e8f0', lineHeight: 1.68 }}>
              This Vercel frontend pairs cleanly with your existing Streamlit + TensorFlow + MediaPipe backend hosted on
              Hugging Face Spaces (`TejassJoshii/EDI-SignSetu`). All root config files are already committed in your
              repository:
            </p>
            <div className="ss-grid-2" style={{ marginTop: '0.9rem' }}>
              <div className="ss-card" style={{ padding: '1rem 1.2rem' }}>
                <div className="ss-card-label">Prepared Repository Files</div>
                <ul style={{ color: '#cbd5e1', lineHeight: 1.7, paddingLeft: '1.1rem', margin: 0 }}>
                  <li>
                    <code>streamlit_app.py</code> — sets working directory cleanly to <code>edi model/</code> for
                    Streamlit Cloud or HF Spaces Streamlit SDK.
                  </li>
                  <li>
                    <code>Dockerfile</code> — Docker SDK build exposing port <code>7860</code> with OpenCV + MediaPipe
                    runtime libs preinstalled.
                  </li>
                  <li>
                    <code>requirements.txt</code> &amp; <code>packages.txt</code> — pinned TensorFlow 2.18, MediaPipe
                    0.10.14, OpenCV headless, and Streamlit-WebRTC dependencies.
                  </li>
                </ul>
              </div>
              <div className="ss-card" style={{ padding: '1rem 1.2rem' }}>
                <div className="ss-card-label">2-Minute Launch Steps</div>
                <ol style={{ color: '#cbd5e1', lineHeight: 1.7, paddingLeft: '1.1rem', margin: 0 }}>
                  <li>
                    Go to <strong>huggingface.co/new-space</strong>, choose <strong>Docker (Blank)</strong>, and connect
                    or push your GitHub repository.
                  </li>
                  <li>Wait for the Space to build (`~3–4 min`) and reach <strong>Running</strong>.</li>
                  <li>
                    Copy your <code>https://&lt;user&gt;-&lt;space&gt;.hf.space</code> URL into the{' '}
                    <strong>Live Translator Studio</strong> tab here (or add{' '}
                    <code>NEXT_PUBLIC_HF_SPACE_URL</code> on Vercel).
                  </li>
                </ol>
              </div>
            </div>
          </div>
        )}
      </main>
    </>
  );
}
