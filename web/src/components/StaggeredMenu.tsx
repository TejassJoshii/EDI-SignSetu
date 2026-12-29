'use client';

import React, { useCallback, useLayoutEffect, useRef, useState } from 'react';
import { gsap } from 'gsap';
import './StaggeredMenu.css';

export interface StaggeredMenuItem {
  id: string;
  label: string;
  sub?: string;
}

export interface StaggeredMenuSocial {
  label: string;
  link: string;
}

interface StaggeredMenuProps {
  items: StaggeredMenuItem[];
  activeId: string;
  onSelect: (id: string) => void;
  socialItems?: StaggeredMenuSocial[];
  colors?: string[];
  accentColor?: string;
  statusTag?: string;
}

export const StaggeredMenu: React.FC<StaggeredMenuProps> = ({
  items,
  activeId,
  onSelect,
  socialItems = [],
  colors = ['#2e1065', '#6b12ff', '#f59e0b'],
  accentColor = '#fbbf24',
  statusTag = 'LIVE VERCEL + HF BRIDGE',
}) => {
  const [open, setOpen] = useState(false);
  const openRef = useRef(false);
  const panelRef = useRef<HTMLElement | null>(null);
  const preLayersRef = useRef<HTMLDivElement | null>(null);
  const preLayerElsRef = useRef<Element[]>([]);
  const plusHRef = useRef<HTMLSpanElement | null>(null);
  const plusVRef = useRef<HTMLSpanElement | null>(null);
  const iconRef = useRef<HTMLSpanElement | null>(null);
  const textInnerRef = useRef<HTMLSpanElement | null>(null);
  const toggleBtnRef = useRef<HTMLButtonElement | null>(null);
  const [textLines, setTextLines] = useState<string[]>(['Menu', 'Close']);
  const openTlRef = useRef<gsap.core.Timeline | null>(null);
  const closeTweenRef = useRef<gsap.core.Tween | null>(null);
  const busyRef = useRef(false);

  useLayoutEffect(() => {
    const ctx = gsap.context(() => {
      const panel = panelRef.current;
      const preContainer = preLayersRef.current;
      const plusH = plusHRef.current;
      const plusV = plusVRef.current;
      const icon = iconRef.current;
      const textInner = textInnerRef.current;
      if (!panel || !plusH || !plusV || !icon || !textInner) return;

      const preLayers = preContainer ? Array.from(preContainer.querySelectorAll('.sm-prelayer')) : [];
      preLayerElsRef.current = preLayers;

      gsap.set([panel, ...preLayers], { xPercent: -100, opacity: 1 });
      gsap.set(plusH, { transformOrigin: '50% 50%', rotate: 0 });
      gsap.set(plusV, { transformOrigin: '50% 50%', rotate: 90 });
      gsap.set(icon, { rotate: 0, transformOrigin: '50% 50%' });
      gsap.set(textInner, { yPercent: 0 });
    });
    return () => ctx.revert();
  }, []);

  const buildOpenTimeline = useCallback(() => {
    const panel = panelRef.current;
    const layers = preLayerElsRef.current;
    if (!panel) return null;

    openTlRef.current?.kill();
    closeTweenRef.current?.kill();

    const itemEls = Array.from(panel.querySelectorAll('.sm-panel-itemLabel'));
    const numberEls = Array.from(panel.querySelectorAll('.sm-panel-list[data-numbering] .sm-panel-item'));
    const socialLinks = Array.from(panel.querySelectorAll('.sm-socials-link'));

    if (itemEls.length) gsap.set(itemEls, { yPercent: 140, rotate: 8 });
    if (numberEls.length) gsap.set(numberEls, { '--sm-num-opacity': 0 });
    if (socialLinks.length) gsap.set(socialLinks, { y: 20, opacity: 0 });

    const tl = gsap.timeline({ paused: true });
    layers.forEach((el, i) => {
      tl.fromTo(el, { xPercent: -100 }, { xPercent: 0, duration: 0.45, ease: 'power4.out' }, i * 0.06);
    });
    const panelStart = layers.length ? layers.length * 0.06 + 0.04 : 0;
    tl.fromTo(panel, { xPercent: -100 }, { xPercent: 0, duration: 0.58, ease: 'power4.out' }, panelStart);

    if (itemEls.length) {
      tl.to(
        itemEls,
        { yPercent: 0, rotate: 0, duration: 0.85, ease: 'power4.out', stagger: { each: 0.08 } },
        panelStart + 0.1
      );
      if (numberEls.length) {
        tl.to(
          numberEls,
          { duration: 0.5, ease: 'power2.out', '--sm-num-opacity': 1, stagger: { each: 0.07 } },
          panelStart + 0.18
        );
      }
    }
    if (socialLinks.length) {
      tl.to(
        socialLinks,
        { y: 0, opacity: 1, duration: 0.45, ease: 'power3.out', stagger: { each: 0.06 } },
        panelStart + 0.25
      );
    }

    openTlRef.current = tl;
    return tl;
  }, []);

  const animateControls = useCallback((opening: boolean) => {
    const icon = iconRef.current;
    const inner = textInnerRef.current;
    if (icon) {
      gsap.to(icon, {
        rotate: opening ? 225 : 0,
        duration: opening ? 0.7 : 0.35,
        ease: opening ? 'power4.out' : 'power3.inOut',
        overwrite: 'auto',
      });
    }
    if (inner) {
      const seq = opening ? ['Menu', 'Close', 'Menu', 'Close'] : ['Close', 'Menu', 'Close', 'Menu'];
      setTextLines(seq);
      gsap.set(inner, { yPercent: 0 });
      const shift = ((seq.length - 1) / seq.length) * 100;
      gsap.to(inner, { yPercent: -shift, duration: 0.6, ease: 'power4.out' });
    }
  }, []);

  const playOpen = useCallback(() => {
    if (busyRef.current) return;
    busyRef.current = true;
    const tl = buildOpenTimeline();
    if (tl) {
      tl.eventCallback('onComplete', () => {
        busyRef.current = false;
      });
      tl.play(0);
    } else {
      busyRef.current = false;
    }
  }, [buildOpenTimeline]);

  const playClose = useCallback(() => {
    openTlRef.current?.kill();
    const panel = panelRef.current;
    if (!panel) return;
    closeTweenRef.current = gsap.to([...preLayerElsRef.current, panel], {
      xPercent: -100,
      duration: 0.3,
      ease: 'power3.in',
      overwrite: 'auto',
      onComplete: () => {
        busyRef.current = false;
      },
    });
  }, []);

  const toggleMenu = useCallback(() => {
    const next = !openRef.current;
    openRef.current = next;
    setOpen(next);
    if (next) playOpen();
    else playClose();
    animateControls(next);
  }, [playOpen, playClose, animateControls]);

  const closeMenu = useCallback(() => {
    if (!openRef.current) return;
    openRef.current = false;
    setOpen(false);
    playClose();
    animateControls(false);
  }, [playClose, animateControls]);

  React.useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      if (
        panelRef.current &&
        !panelRef.current.contains(e.target as Node) &&
        toggleBtnRef.current &&
        !toggleBtnRef.current.contains(e.target as Node)
      ) {
        closeMenu();
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, [open, closeMenu]);

  return (
    <div
      className="staggered-menu-wrapper"
      style={{ '--sm-accent': accentColor } as React.CSSProperties}
      data-position="left"
      data-open={open || undefined}
    >
      <div ref={preLayersRef} className="sm-prelayers" aria-hidden="true">
        {colors.slice(0, 3).map((bg, idx) => (
          <div key={idx} className="sm-prelayer" style={{ background: bg }} />
        ))}
      </div>

      <header className="staggered-menu-header">
        <button
          ref={toggleBtnRef}
          type="button"
          className="sm-toggle"
          onClick={toggleMenu}
          aria-expanded={open}
          aria-controls="staggered-menu-panel"
        >
          <span className="sm-toggle-textWrap" aria-hidden="true">
            <span ref={textInnerRef} className="sm-toggle-textInner">
              {textLines.map((line, i) => (
                <span key={i} className="sm-toggle-line">
                  {line}
                </span>
              ))}
            </span>
          </span>
          <span ref={iconRef} className="sm-icon" aria-hidden="true">
            <span ref={plusHRef} className="sm-icon-line" />
            <span ref={plusVRef} className="sm-icon-line" />
          </span>
        </button>

        <div className="sm-brand-badge">🤟 SIGNSETU · {statusTag}</div>
      </header>

      <aside id="staggered-menu-panel" ref={panelRef} className="staggered-menu-panel" aria-hidden={!open}>
        <div className="sm-panel-inner">
          <ul className="sm-panel-list" role="list" data-numbering="true">
            {items.map((item) => (
              <li key={item.id} className="sm-panel-itemWrap">
                <button
                  type="button"
                  className="sm-panel-item"
                  data-active={activeId === item.id || undefined}
                  onClick={() => {
                    onSelect(item.id);
                    closeMenu();
                  }}
                >
                  <span className="sm-panel-itemLabel">
                    {item.label}
                    {item.sub ? <span className="sm-panel-sub">{item.sub}</span> : null}
                  </span>
                </button>
              </li>
            ))}
          </ul>

          {socialItems.length > 0 && (
            <div className="sm-socials">
              <h3 className="sm-socials-title">Repository &amp; Backend</h3>
              <ul className="sm-socials-list">
                {socialItems.map((s) => (
                  <li key={s.label}>
                    <a href={s.link} target="_blank" rel="noopener noreferrer" className="sm-socials-link">
                      {s.label}
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </aside>
    </div>
  );
};

export default StaggeredMenu;
