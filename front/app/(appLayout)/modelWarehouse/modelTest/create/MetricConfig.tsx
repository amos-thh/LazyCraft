import React, { useEffect, useState } from 'react'
import { Button, Card, Col, Row, Select, Space, Spin, Tag, Tooltip, Typography, Divider } from 'antd'
import { ExclamationCircleOutlined, InfoCircleOutlined, ReloadOutlined } from '@ant-design/icons'
import { analyzeDatasetMetrics, getSupportedMetrics } from '@/infrastructure/api/modelTest'
import Toast from '@/app/components/base/flash-notice'

const { Text } = Typography
const { Option } = Select

interface Metric {
  name: string
  description: string
}

interface DatasetMetricConfig {
  dataset_id: number
  dataset_name: string
  metrics: string[]
}

interface MetricConfigProps {
  datasets: { dataset_id: number; dataset_name: string; dataset_type: string }[]
  dataset_type?: string
  onDatasetsMetricsChange: (datasetsMetrics: DatasetMetricConfig[]) => void
}

const MetricConfig: React.FC<MetricConfigProps> = ({ datasets, dataset_type = 'offline', onDatasetsMetricsChange }) => {
  const [supportedMetrics, setSupportedMetrics] = useState<Metric[]>([])
  const [datasetConfigs, setDatasetConfigs] = useState<DatasetMetricConfig[]>([])
  const [analyzing, setAnalyzing] = useState<Record<number, boolean>>({})
  const [loading, setLoading] = useState(false)

  // 获取支持的指标列表
  useEffect(() => {
    const fetchSupportedMetrics = async () => {
      try {
        const res: any = await getSupportedMetrics({
          url: '/model_evalution/supported_metrics',
        })
        if (res?.result?.metrics) {
          setSupportedMetrics(res.result.metrics)
        }
      } catch (error) {
        console.error('获取支持的指标列表失败:', error)
      }
    }
    fetchSupportedMetrics()
  }, [])

  // 初始化数据集配置
  useEffect(() => {
    if (!datasets || datasets.length === 0) {
      setDatasetConfigs([])
      onDatasetsMetricsChange([])
      return
    }

    const configs = datasets.map(ds => ({
      dataset_id: ds.dataset_id,
      dataset_name: ds.dataset_name,
      metrics: [] as string[],
    }))
    setDatasetConfigs(configs)
  }, [datasets])

  // 分析单个数据集并推荐指标
  const handleAnalyzeDataset = async (datasetId: number, dsType?: string) => {
    setAnalyzing(prev => ({ ...prev, [datasetId]: true }))
    const targetDatasetType = dsType || dataset_type

    try {
      const res: any = await analyzeDatasetMetrics({
        url: '/model_evalution/analyze_dataset_metrics',
        body: {
          dataset_ids: [datasetId],
          dataset_type: targetDatasetType,
        },
      })

      if (res?.result && Array.isArray(res.result) && res.result.length > 0) {
        const datasetResult = res.result[0]
        const recommendedMetrics = datasetResult.metrics?.map((m: any) => m.metric_name || m.name) || []

        // 更新该数据集的指标配置
        const updated = datasetConfigs.map(config =>
          config.dataset_id === datasetId
            ? { ...config, metrics: recommendedMetrics }
            : config
        )
        setDatasetConfigs(updated)
        onDatasetsMetricsChange(updated)

        Toast.notify({ type: 'success', message: `数据集 ${datasetId} 分析完成` })
      }
    } catch (error: any) {
      Toast.notify({ type: 'error', message: error?.message || '分析失败，请重试' })
    } finally {
      setAnalyzing(prev => ({ ...prev, [datasetId]: false }))
    }
  }

  // 批量分析所有数据集
  const handleAnalyzeAll = async () => {
    if (!datasets || datasets.length === 0) {
      Toast.notify({ type: 'error', message: '请先选择数据集' })
      return
    }

    setLoading(true)
    try {
      const res: any = await analyzeDatasetMetrics({
        url: '/model_evalution/analyze_dataset_metrics',
        body: {
          dataset_ids: datasets.map(d => d.dataset_id),
          dataset_type: dataset_type,
        },
      })

      if (res?.result && Array.isArray(res.result)) {
        const updated = datasetConfigs.map(config => {
          const datasetResult = res.result.find(
            (d: any) => d.dataset_id === config.dataset_id
          )
          if (datasetResult) {
            return {
              ...config,
              metrics: datasetResult.metrics?.map((m: any) => m.metric_name || m.name) || [],
            }
          }
          return config
        })
        setDatasetConfigs(updated)
        onDatasetsMetricsChange(updated)
        Toast.notify({ type: 'success', message: '所有数据集分析完成' })
      }
    } catch (error: any) {
      Toast.notify({ type: 'error', message: error?.message || '分析失败，请重试' })
    } finally {
      setLoading(false)
    }
  }

  // 切换指标选择状态
  const handleMetricChange = (datasetId: number, selectedMetrics: string[]) => {
    const updated = datasetConfigs.map(config => {
      if (config.dataset_id === datasetId) {
        return { ...config, metrics: selectedMetrics }
      }
      return config
    })
    setDatasetConfigs(updated)
    onDatasetsMetricsChange(updated)
  }

  // 获取指标描述
  const getMetricDescription = (name: string) => {
    const supported = supportedMetrics.find(m => m.name === name)
    return supported?.description || '自定义指标'
  }

  if (!datasets || datasets.length === 0) {
    return (
      <div style={{ marginTop: 16 }}>
        <Card size="small" style={{ background: '#f5f5f5' }}>
          <div style={{ textAlign: 'center', color: '#666' }}>
            <InfoCircleOutlined style={{ marginRight: 8 }} />
            请先选择数据集
          </div>
        </Card>
      </div>
    )
  }

  return (
    <div style={{ marginTop: 16 }}>
      <div style={{ marginBottom: 16, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <div>
          <Text strong>评估指标配置</Text>
          <Tooltip title="系统将根据每个数据集的特征自动推荐合适的评估指标，您也可以手动调整">
            <ExclamationCircleOutlined style={{ marginLeft: 8, color: '#1890ff' }} />
          </Tooltip>
        </div>
        <Space>
          <Button
            icon={<ReloadOutlined />}
            onClick={handleAnalyzeAll}
            loading={loading}
            type="primary"
          >
            分析所有数据集
          </Button>
        </Space>
      </div>

      <Divider style={{ margin: '12px 0' }} />

      {datasetConfigs.map(config => (
        <Card
          key={config.dataset_id}
          size="small"
          style={{ marginBottom: 16 }}
          title={
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <Text strong>{config.dataset_name} (ID: {config.dataset_id})</Text>
              <Button
                size="small"
                icon={<ReloadOutlined />}
                onClick={() => handleAnalyzeDataset(config.dataset_id, datasets.find(d => d.dataset_id === config.dataset_id)?.dataset_type || 'offline')}
                loading={analyzing[config.dataset_id]}
              >
                分析此数据集
              </Button>
            </div>
          }
        >
          <div style={{ marginBottom: 8 }}>
            <Text type="secondary">推荐指标（已选择 {config.metrics.length} 个）</Text>
          </div>
          <Select
            mode="multiple"
            style={{ width: '100%' }}
            placeholder="请选择评估指标"
            value={config.metrics}
            optionLabelProp="label"
            onChange={(values) => handleMetricChange(config.dataset_id, values)}
          >
            {supportedMetrics.map(metric => (
              <Option
                key={metric.name}
                value={metric.name}
                label={metric.name}
                title={metric.description}
              >
                <Tooltip>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>{metric.name}</span>
                    <InfoCircleOutlined style={{ fontSize: 12, color: '#999' }} />
                  </div>
                </Tooltip>
              </Option>
            ))}
          </Select>
        </Card>
      ))}
    </div>
  )
}

export default MetricConfig
