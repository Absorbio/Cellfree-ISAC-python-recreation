# set_default_plot.py
import matplotlib.pyplot as plt
from matplotlib import rcParams

def set_default_plot():
    """
    Set default plotting parameters to mimic MATLAB styling.
    """
    # Line properties
    rcParams['lines.linewidth'] = 2
    rcParams['axes.linewidth'] = 1
    rcParams['axes.labelsize'] = 12
    rcParams['axes.titlesize'] = 12
    rcParams['font.family'] = 'Arial'
    
    # Figure size calculation (approximate MATLAB logic)
    figure_size = 460
    figure_x = figure_size * (1 + 5**0.5) / 4
    figure_y = figure_size / 2

    # Get screen size (Matplotlib cannot fully replicate MATLAB screen positioning)
    # We'll just use a reasonable default figure size in inches
    dpi = 100  # approximate screen DPI
    fig_width = (figure_x * 2) / dpi
    fig_height = (figure_y * 2) / dpi

    plt.rcParams['figure.figsize'] = [fig_width, fig_height]

    # Reset color cycle to default
    plt.rcParams['axes.prop_cycle'] = plt.rcParamsDefault['axes.prop_cycle']
