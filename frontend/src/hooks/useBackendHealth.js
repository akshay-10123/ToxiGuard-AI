import { useCallback, useEffect, useState } from 'react'
import { extractApiError, toxiguardApi } from '../services/api'

export function useBackendHealth() {
  const [health, setHealth] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const refreshHealth = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await toxiguardApi.getHealth()
      setHealth(data)
    } catch (err) {
      setError(extractApiError(err))
      setHealth(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshHealth()
  }, [refreshHealth])

  return { health, loading, error, refreshHealth }
}
