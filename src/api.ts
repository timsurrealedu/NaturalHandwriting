export async function api<T>(path: string, body?: unknown, method = body === undefined ? 'GET' : 'POST'): Promise<T> {
  const response = await fetch('/api' + path, { method, credentials: 'same-origin',
    headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body) });
  const result = await response.json().catch(() => ({ error: 'The local service returned an unreadable response.' }));
  if (!response.ok) throw new Error(result.error || `The request failed (${response.status}).`);
  return result as T;
}

export async function download(path: string, name: string) {
  const response = await fetch('/api' + path, { credentials: 'same-origin' });
  if (!response.ok) throw new Error((await response.json()).error || 'The export could not be prepared.');
  saveBlob(await response.blob(), name);
}

export function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = name.replace(/[<>:"/\\|?*\x00-\x1f]/g, '-');
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

export function fileData(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('This file could not be read.'));
    reader.readAsDataURL(file);
  });
}
