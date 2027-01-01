try {
  const savedTheme = localStorage.getItem('color-scheme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    document.querySelector('meta[name="color-scheme"]').content = savedTheme;
  }
} catch (error) {
  console.warn('Could not restore the saved theme:', error);
}
