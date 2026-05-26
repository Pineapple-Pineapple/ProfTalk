export async function queryProfTalk(query) {
  const res = await fetch(`${import.meta.env.BASE_URL}api/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query }),
  })
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}
