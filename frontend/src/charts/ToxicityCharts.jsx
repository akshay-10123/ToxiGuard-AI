import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const PIE_COLORS = ['#e11d48', '#10b981']

function EmptyChart({ message = 'No prediction data available yet.' }) {
  return (
    <div className="flex h-64 items-center justify-center rounded-xl border border-dashed border-slate-200 text-sm text-slate-500 dark:border-slate-800 dark:text-slate-400">
      {message}
    </div>
  )
}

export function ToxicityPieChart({ data = [] }) {
  const hasValues = data.some((d) => d.value > 0)
  if (!hasValues) return <EmptyChart />

  return (
    <ResponsiveContainer width="100%" height={270}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%"
          cy="50%"
          innerRadius={62}
          outerRadius={95}
          paddingAngle={4}
        >
          {data.map((entry, idx) => (
            <Cell key={entry.name} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
          ))}
        </Pie>
        <Tooltip />
        <Legend />
      </PieChart>
    </ResponsiveContainer>
  )
}

export function LanguageDistributionChart({ data = [] }) {
  if (!data.length) return <EmptyChart />

  return (
    <ResponsiveContainer width="100%" height={270}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: 0, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
        <XAxis dataKey="language" tick={{ fontSize: 11 }} angle={-15} textAnchor="end" interval={0} />
        <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
        <Tooltip />
        <Bar dataKey="count" name="Comments" fill="#6366f1" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function PredictionsTrendChart({ data = [] }) {
  if (!data.length) return <EmptyChart />

  return (
    <ResponsiveContainer width="100%" height={270}>
      <AreaChart data={data} margin={{ top: 10, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
        <XAxis dataKey="date" tick={{ fontSize: 11 }} />
        <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
        <Tooltip />
        <Legend />
        <Area type="monotone" dataKey="toxic" name="Toxic" stroke="#e11d48" fill="#e11d48" fillOpacity={0.2} />
        <Area type="monotone" dataKey="non_toxic" name="Non-toxic" stroke="#10b981" fill="#10b981" fillOpacity={0.2} />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export function LanguageToxicityChart({ data = [] }) {
  if (!data.length) return <EmptyChart />

  return (
    <ResponsiveContainer width="100%" height={270}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: 0, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
        <XAxis dataKey="language" tick={{ fontSize: 11 }} angle={-15} textAnchor="end" interval={0} />
        <YAxis allowDecimals={false} tick={{ fontSize: 12 }} />
        <Tooltip />
        <Legend />
        <Bar dataKey="toxic" stackId="a" name="Toxic" fill="#e11d48" radius={[0, 0, 0, 0]} />
        <Bar dataKey="non_toxic" stackId="a" name="Non-toxic" fill="#10b981" radius={[6, 6, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function AttributionBarChart({ data = [] }) {
  if (!data.length) return <EmptyChart message="Run an explanation to view token attribution scores." />

  const topItems = data.slice(0, 12)
  return (
    <ResponsiveContainer width="100%" height={Math.max(240, topItems.length * 32)}>
      <BarChart data={topItems} layout="vertical" margin={{ top: 6, right: 20, left: 40, bottom: 6 }}>
        <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
        <XAxis type="number" tick={{ fontSize: 11 }} />
        <YAxis type="category" dataKey="word" width={95} tick={{ fontSize: 12 }} />
        <Tooltip />
        <Bar dataKey="score" name="Integrated Gradients Score" radius={[0, 4, 4, 0]}>
          {topItems.map((entry, idx) => (
            <Cell
              key={`${entry.word}-${idx}`}
              fill={entry.score >= 0 ? '#e11d48' : '#10b981'}
            />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
