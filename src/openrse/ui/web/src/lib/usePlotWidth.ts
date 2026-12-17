import { useLayoutEffect, useRef, useState } from 'react'

export function usePlotWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const plot = ref.current
    if (!plot) return
    const measure = () => setWidth(plot.clientWidth)
    measure()
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', measure)
      return () => window.removeEventListener('resize', measure)
    }
    // Layout pixels match the SVG viewBox even when the workbench is zoomed.
    const observer = new ResizeObserver(measure)
    observer.observe(plot)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}
