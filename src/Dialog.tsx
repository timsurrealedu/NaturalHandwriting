import { useLayoutEffect, useRef, type ReactNode } from 'react';

export function Dialog({ title, onClose, children, busy = false, wide = false }: {
  title: string; onClose: () => void; children: ReactNode; busy?: boolean; wide?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useLayoutEffect(() => {
    const dialog = ref.current!, trigger = document.activeElement;
    dialog.showModal(); dialog.querySelector<HTMLElement>('[data-autofocus]')?.focus();
    return () => { dialog.close(); if (trigger instanceof HTMLElement && trigger.isConnected) trigger.focus({ preventScroll: true }); };
  }, []);
  return <dialog ref={ref} className={wide ? 'dialog dialog-wide' : 'dialog'} aria-label={title}
    onCancel={event => { event.preventDefault(); if (!busy) onClose(); }}>
    <header className="dialog-header"><h2>{title}</h2><button className="quiet" onClick={onClose} disabled={busy}>Close</button></header>
    {children}
  </dialog>;
}
