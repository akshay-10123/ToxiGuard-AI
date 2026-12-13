import axios from 'axios'

const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '/api',
  timeout: 45000,
  headers: {
    'Content-Type': 'application/json',
  },
})

export function extractApiError(error) {
  if (error?.response?.data?.message) {
    return {
      code: error.response.data.error || 'API_ERROR',
      message: error.response.data.message,
      status: error.response.status,
    }
  }
  if (error?.code === 'ECONNABORTED') {
    return {
      code: 'TIMEOUT',
      message: 'Request timed out. CPU inference or Integrated Gradients may take longer on long inputs.',
      status: 0,
    }
  }
  return {
    code: 'NETWORK_ERROR',
    message: 'Cannot reach the Flask backend. Ensure the backend server is running on port 5000.',
    status: 0,
  }
}

export const toxiguardApi = {
  async getHealth() {
    const { data } = await apiClient.get('/health')
    return data
  },

  async predictComment(text, language = 'auto') {
    const { data } = await apiClient.post('/predict', { text, language })
    return data
  },

  async explainComment(text, language = 'auto') {
    const { data } = await apiClient.post('/explain', { text, language })
    return data
  },

  async getAnalytics() {
    const { data } = await apiClient.get('/analytics')
    return data
  },

  async getHistory({ search = '', language = 'all', prediction = 'all', limit = 50, offset = 0 } = {}) {
    const params = { limit, offset }
    if (search.trim()) params.search = search.trim()
    if (language && language !== 'all') params.language = language
    if (prediction && prediction !== 'all') params.prediction = prediction
    const { data } = await apiClient.get('/history', { params })
    return data
  },

  async deleteHistoryItem(id) {
    const { data } = await apiClient.delete(`/history/${id}`)
    return data
  },

  async clearHistory() {
    const { data } = await apiClient.delete('/history')
    return data
  },
}
