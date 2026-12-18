export async function queryProfTalk(query) {
  const res = await fetch(`${import.meta.env.BASE_URL}api/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query }),
  })
  if (res.status === 429) {
    const { detail } = await res.json()
    return { kind: 'limit', answer: detail.message }
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`)
  return res.json()
}
